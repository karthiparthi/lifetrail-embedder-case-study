"""
Tiny semantic-search API: documents are embedded by the shared TEI server and
stored in a local, embedded Chroma. The service itself never loads a model,
so it stays ~100 MiB however many copies of it run.

    POST /documents  {"texts": ["...", "..."]}
    GET  /search?q=...&k=3
"""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager

import chromadb
import httpx
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from embed_client import EmbedClient, EmbedderError
from samples import SAMPLE_DOCS

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # A search should fail in seconds when the embedder is down, not hang.
    client = EmbedClient(os.environ.get("EMBEDDER_URL", "http://localhost:8080"), timeout=3, budget=4)
    await client.wait_ready()
    # One collection per embedding model: vectors from two models are not comparable.
    col = chromadb.PersistentClient(path=os.environ.get("CHROMA_PATH", "./chroma")).get_or_create_collection(
        "docs_e5_small", metadata={"hnsw:space": "cosine"}
    )
    if col.count() == 0:
        col.add(
            ids=[str(uuid.uuid4()) for _ in SAMPLE_DOCS],
            documents=SAMPLE_DOCS,
            embeddings=await client.passages(SAMPLE_DOCS),
        )
    state.update(client=client, col=col)
    yield
    await client.aclose()


app = FastAPI(title="shared-embedder search demo", lifespan=lifespan)


class NewDocs(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)


class Hit(BaseModel):
    text: str
    score: float


@app.post("/documents")
async def add_documents(body: NewDocs) -> dict:
    vectors = await state["client"].passages(body.texts)
    ids = [str(uuid.uuid4()) for _ in body.texts]
    state["col"].add(ids=ids, documents=body.texts, embeddings=vectors)
    return {"added": len(ids)}


@app.get("/search")
async def search(q: str = Query(min_length=1), k: int = Query(3, ge=1, le=20)) -> list[Hit]:
    try:
        vec = await state["client"].query(q)
    except (EmbedderError, httpx.HTTPError) as exc:  # embedder down: 503, not a bare 500
        raise HTTPException(503, f"embedder unavailable: {exc}") from exc
    res = state["col"].query(query_embeddings=[vec], n_results=k)
    return [
        Hit(text=doc, score=round(1 - dist, 4))
        for doc, dist in zip(res["documents"][0], res["distances"][0])
    ]
