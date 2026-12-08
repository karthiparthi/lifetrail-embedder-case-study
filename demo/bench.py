"""
In-process ONNX vs the shared TEI server, same int8 model file, same CPU cap.

Measures, one call at a time:
  - latency to embed one short search question and one 512-token document;
  - RAM the in-process model adds to a Python process (RSS);
  - parity: cosine between the two paths' vectors (should be ~1.0);
  - the pooling trap: cosine between mean-pooled and CLS-pooled vectors.

TEI's own RAM is read from the host with `docker stats` (see run-bench.sh),
since a container cannot see another container's memory.

    docker compose run --rm demo python bench.py [--n 50]
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import os
import statistics
import time

import numpy as np
import psutil

from embed_client import EmbedClient
from samples import LONG_DOC, SAMPLE_DOCS

QUESTIONS = [
    "heavy rain and flooding",
    "how do consumer groups share work",
    "கடற்கரைக்கு போனது",  # going to the beach
    "feeling fitter after exercise",
]


def rss_mib() -> float:
    gc.collect()
    return psutil.Process().memory_info().rss / 2**20


def pct(samples: list[float], p: float) -> float:
    return float(np.percentile(samples, p))


def summarize(name: str, ms: list[float]) -> str:
    return f"{name:<34} median {statistics.median(ms):7.1f} ms   p95 {pct(ms, 95):7.1f} ms"


async def time_async(fn, n: int) -> list[float]:
    out = []
    for i in range(n):
        t = time.perf_counter()
        await fn(i)
        out.append((time.perf_counter() - t) * 1000)
    return out


def time_sync(fn, n: int) -> list[float]:
    out = []
    for i in range(n):
        t = time.perf_counter()
        fn(i)
        out.append((time.perf_counter() - t) * 1000)
    return out


def cos(a: list[float], b: list[float]) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


async def main(n: int, threads: int) -> None:
    base_rss = rss_mib()
    print(f"CPUs visible: {os.cpu_count()}  (container capped by compose `cpus: 2`)")
    print(f"python process RSS before any model: {base_rss:.0f} MiB\n")

    # ---- TEI over HTTP ----------------------------------------------------
    async with EmbedClient(os.environ["EMBEDDER_URL"]) as tei:
        await tei.wait_ready()
        await tei.query("warmup")
        await tei.passages([LONG_DOC])
        tei_q = await time_async(lambda i: tei.query(QUESTIONS[i % len(QUESTIONS)]), n)
        tei_d = await time_async(lambda i: tei.passages([LONG_DOC]), max(5, n // 5))
        tei_vecs_q = [await tei.query(q) for q in QUESTIONS]
        tei_vecs_d = await tei.passages(SAMPLE_DOCS)
    after_tei_rss = rss_mib()

    # ---- in-process onnxruntime --------------------------------------------
    from inprocess import InProcessE5

    before_load = rss_mib()
    t = time.perf_counter()
    local = InProcessE5(os.environ["MODEL_DIR"], threads=threads)
    load_s = time.perf_counter() - t
    local.query("warmup")
    local.passages([LONG_DOC])
    loaded_rss = rss_mib()
    ip_q = time_sync(lambda i: local.query(QUESTIONS[i % len(QUESTIONS)]), n)
    ip_d = time_sync(lambda i: local.passages([LONG_DOC]), max(5, n // 5))
    peak_rss = rss_mib()
    ip_vecs_q = [local.query(q) for q in QUESTIONS]
    ip_vecs_d = local.passages(SAMPLE_DOCS)
    cls_vecs_d = local.passages(SAMPLE_DOCS, pooling="cls")

    print("Latency, one call at a time")
    print(summarize("TEI       question", tei_q))
    print(summarize("in-proc   question", ip_q))
    print(summarize("TEI       512-token document", tei_d))
    print(summarize("in-proc   512-token document", ip_d))

    print("\nRAM of the Python process (RSS)")
    print(f"  calling TEI over HTTP (client only):  {after_tei_rss:6.0f} MiB")
    print(f"  after loading the model in-process:   {loaded_rss:6.0f} MiB "
          f"(+{loaded_rss - before_load:.0f} MiB, load took {load_s:.1f} s)")
    print(f"  after the timing loops:               {peak_rss:6.0f} MiB")

    q_par = [cos(a, b) for a, b in zip(tei_vecs_q, ip_vecs_q)]
    d_par = [cos(a, b) for a, b in zip(tei_vecs_d, ip_vecs_d)]
    trap = [cos(a, b) for a, b in zip(ip_vecs_d, cls_vecs_d)]
    print("\nParity, TEI vs in-process (cosine, 1.0 = identical)")
    print(f"  questions  min {min(q_par):.4f}  median {statistics.median(q_par):.4f}")
    print(f"  documents  min {min(d_par):.4f}  median {statistics.median(d_par):.4f}")
    print("Pooling trap: mean-pooled vs CLS-pooled, same model, same text")
    print(f"  documents  min {min(trap):.4f}  median {statistics.median(trap):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="question calls per path")
    ap.add_argument("--threads", type=int, default=2, help="onnxruntime intra-op threads")
    args = ap.parse_args()
    asyncio.run(main(args.n, args.threads))
