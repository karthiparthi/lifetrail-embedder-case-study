"""Unit tests for EmbedClient against a fake TEI (httpx.MockTransport). No server needed."""

import asyncio

import httpx
import pytest

from embed_client import EmbedClient, EmbedderError, normalize_text

DIMS = 4


def fake_tei(responses: list, seen: list):
    """Answers /embed with the next item: an int status, or 'ok' for real vectors."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = __import__("json").loads(request.content)
        seen.append(body["inputs"])
        nxt = responses.pop(0) if responses else "ok"
        if nxt == "ok":
            return httpx.Response(200, json=[[0.5] * DIMS for _ in body["inputs"]])
        if nxt == "hang":
            raise httpx.ConnectError("refused")
        return httpx.Response(nxt, json={"error": "x"})

    return handler


def client(responses: list, seen: list, **kw) -> EmbedClient:
    http = httpx.AsyncClient(base_url="http://tei", transport=httpx.MockTransport(fake_tei(responses, seen)))
    kw.setdefault("dimensions", DIMS)
    return EmbedClient("http://tei", backoff=0.001, client=http, **kw)


def test_prefixes_and_normalisation():
    seen: list = []
    c = client([], seen)
    asyncio.run(c.query("rain\u200b"))
    asyncio.run(c.passages(["a", "b"]))
    assert seen == [["query: rain"], ["passage: a", "passage: b"]]


def test_splits_into_batches_of_eight():
    seen: list = []
    vecs = asyncio.run(client([], seen).passages([str(i) for i in range(19)]))
    assert [len(b) for b in seen] == [8, 8, 3]
    assert len(vecs) == 19


def test_retries_5xx_and_connection_errors_then_succeeds():
    seen: list = []
    vec = asyncio.run(client([503, "hang", 429], seen).query("x"))
    assert len(seen) == 4 and len(vec) == DIMS


def test_gives_up_after_retries():
    seen: list = []
    with pytest.raises(EmbedderError):
        asyncio.run(client([500] * 10, seen, retries=2).query("x"))
    assert len(seen) == 3


def test_client_errors_are_not_retried():
    seen: list = []
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(client([413], seen).query("x"))
    assert len(seen) == 1


def test_total_budget_caps_retries():
    seen: list = []
    c = client([500] * 100, seen, retries=50, budget=0.2)
    c._backoff = 0.05
    with pytest.raises(EmbedderError, match="within 0.2s"):
        asyncio.run(c.query("x"))


def test_wrong_dimension_is_an_error():
    seen: list = []
    with pytest.raises(EmbedderError, match="dims"):
        asyncio.run(client([], seen, dimensions=384).query("x"))  # fake returns 4 dims


def test_nfc_folds_tamil_vowel_sign():
    # U+0BCA (one code point) vs U+0BC6 + U+0BBE (two): the same syllable on screen
    assert normalize_text("\u0b95\u0bca") == normalize_text("\u0b95\u0bc6\u0bbe")
