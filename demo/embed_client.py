"""
Async client for a text-embeddings-inference (TEI) server serving an e5 model.

The e5 conventions live HERE, on the caller's side, not in the server:
  - "query: " before a search question, "passage: " before a stored document
    (e5 was trained with these prefixes; leaving them off costs recall);
  - Unicode NFC + removal of zero-width characters, so the same word typed on
    two keyboards embeds to the same vector.
The server only tokenises (truncating at 512 tokens), mean-pools and
L2-normalises. Keeping the conventions client-side means an in-process model
and the HTTP server are fed byte-identical text and return the same vector.

Failure policy: a per-request timeout and a few retries with exponential
backoff on connection errors, timeouts, 429 and 5xx, all inside a total time
budget per call, so a dead embedder costs a search seconds, not the sum of
every retry. Anything else (a 4xx caused by the request itself) fails at once;
retrying would not change the answer.
"""

from __future__ import annotations

import asyncio
import re
import unicodedata

import httpx

_INVISIBLE = re.compile("[​‌‍⁠﻿]")


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", _INVISIBLE.sub("", text))


class EmbedderError(RuntimeError):
    pass


class EmbedClient:
    # TEI's ONNX CPU backend accepts at most 8 inputs per /embed request.
    BATCH = 8

    def __init__(
        self,
        base_url: str,
        *,
        dimensions: int = 384,
        timeout: float = 10.0,
        retries: int = 3,
        budget: float = 10.0,
        backoff: float = 0.25,
        client: httpx.AsyncClient | None = None,
    ):
        self._dims = dimensions
        self._retries = retries
        self._backoff = backoff
        self._budget = budget
        self._http = client or httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout)

    async def __aenter__(self) -> "EmbedClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def query(self, text: str) -> list[float]:
        return (await self._embed(["query: " + normalize_text(text)]))[0]

    async def passages(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(["passage: " + normalize_text(t) for t in texts])

    async def wait_ready(self, seconds: float = 120.0) -> None:
        """Block until the server answers, for cold starts where callers boot first."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + seconds
        while True:
            try:
                await self.query("warmup")
                return
            except (httpx.TransportError, EmbedderError):
                if loop.time() >= deadline:
                    raise
                await asyncio.sleep(2)

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            out.extend(await self._post(texts[i : i + self.BATCH]))
        if len(out) != len(texts) or any(len(v) != self._dims for v in out):
            raise EmbedderError(
                f"got {len(out)} vectors for {len(texts)} texts; expected {self._dims} dims each"
            )
        return out

    async def _post(self, batch: list[str]) -> list[list[float]]:
        try:
            async with asyncio.timeout(self._budget):
                return await self._post_with_retries(batch)
        except TimeoutError as exc:
            raise EmbedderError(f"embedder gave no answer within {self._budget:g}s") from exc

    async def _post_with_retries(self, batch: list[str]) -> list[list[float]]:
        body = {"inputs": batch, "truncate": True, "normalize": True}
        for attempt in range(self._retries + 1):
            try:
                resp = await self._http.post("/embed", json=body)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise EmbedderError(f"embedder answered {resp.status_code}")
                resp.raise_for_status()
                return resp.json()
            except (httpx.TransportError, EmbedderError):
                if attempt == self._retries:
                    raise
                await asyncio.sleep(self._backoff * 2**attempt)
        raise AssertionError("unreachable")
