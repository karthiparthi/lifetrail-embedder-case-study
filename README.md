# One model copy instead of two: moving a Python app's embeddings to a shared Rust server

A case study from **LifeTrail**, a voice-diary app I build and run alone: FastAPI + Kafka
microservices on a single 2-vCPU, 4 GiB cloud VM (an AWS t3.medium). In December 2026 I moved
text embedding out of two Python services and into one shared
[Hugging Face text-embeddings-inference (TEI)](https://github.com/huggingface/text-embeddings-inference)
container. This repo explains the decision, shows the numbers, and has a small runnable demo
of the same setup.

> **Credit, up front.** TEI is Hugging Face's open-source project (Apache-2.0), written in Rust.
> **I did not write the server.** My work was the integration around it: choosing it, serving
> the exact model file my services already used, the client and its failure policy, the parity
> checks that proved no re-embedding was needed, and the measurements. The model is
> [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
> (MIT), in the int8 ONNX export by [Xenova](https://huggingface.co/Xenova/multilingual-e5-small).

## The problem

LifeTrail does semantic search over diary entries written in English and Tamil. Two services needed
the same embedding model:

- the **worker** embeds each new entry (a "passage") after analysis;
- the **query** service embeds each search question.

Each loaded its own in-process copy of multilingual-e5-small (int8 ONNX, 384 dims) with onnxruntime.
On the production box that cost **490 MiB (worker) + 441 MiB (query)**, with only **924 MiB of
3,832 MiB available**. Without the model, each of those services uses 70–130 MiB. The model was
most of their memory, and it was loaded twice.

## Options I weighed

| Option | Why not / why |
|---|---|
| Keep two in-process copies | The RAM problem itself. A third service that needs embeddings would add a third copy. |
| A bigger VM (t3.large) | Doubles the bill to fix a duplication. Measure first. |
| Rewrite the services in Rust | Would save maybe ~500 MiB at best, at the cost of months of solo work and new bugs in saga and billing code. The model, not Python, was the heavy part. |
| Own small Python embedding service | One copy, but I would own the batching, the HTTP server, health checks, and the tuning. |
| A hosted embedding API | Diary text would leave the box. A privacy line I don't cross for this app. Also adds cost per call. |
| **TEI, self-hosted** ✅ | One copy. Maintained by Hugging Face, built for exactly this, with batching, `/health`, and a CPU ONNX backend. It can serve the **same int8 file**, so existing vectors stay valid. |

The rule I took from it: **use Rust where someone else maintains it.** Don't rewrite your own
services in a new language to chase memory that a shared component can save.

## Architecture

```mermaid
flowchart LR
    subgraph Before["Before: one model copy per service"]
        W1["worker<br/>(Python + e5-small ONNX)<br/>490 MiB"] --> C1[(ChromaDB)]
        Q1["query<br/>(Python + e5-small ONNX)<br/>441 MiB"] --> C1
    end

    subgraph After["After: one shared copy"]
        W2["worker<br/>~100 MiB"] -- "POST /embed<br/>'passage: …'" --> E["embedder<br/>TEI (Rust), cpu-1.10<br/>e5-small int8, --pooling mean<br/>~450 MiB"]
        Q2["query<br/>~100 MiB"] -- "POST /embed<br/>'query: …'" --> E
        W2 --> C2[(ChromaDB)]
        Q2 --> C2
        I["embedder-init<br/>(one-shot: pinned download<br/>+ sha256 check)"] -. model volume .-> E
    end
```

- The embedder has **no public port**; only the two services reach it on the internal network.
- A one-shot `embedder-init` container downloads the model files at pinned revisions, checks
  their sha256, and exits. Later starts make no network call.
- Both services keep a fallback: with `EMBEDDER_URL` unset they load the model in-process as
  before. The change is one environment variable to roll back.
- Worker and query start once the embedder has *started*, not once it is *healthy*. An embedder
  that never comes up must not stop transcription or keyword search from starting. The client
  waits up to 120 s for it on a cold start.

## Results in production (LifeTrail's own measurements, 2026-12-06/07)

On the t3.medium (2 vCPU, 3,832 MiB):

| | Before | After |
|---|---|---|
| worker + query RAM | 490 + 441 MiB | ~100 MiB each (127 + 100, later 98 + 110) |
| embedder RAM | – | ~450 MiB (474, later 449) |
| RAM available on the box | 924 MiB | 1,000 MiB right after (other changes later took it to 1,530) |
| Embed one search question | (in-process, not timed separately) | 74–76 ms |
| Vectors re-embedded | – | **none** |

Correctness, measured before shipping, on a local copy:

- **Questions:** cosine 1.0000 against the in-process model, and identical top-10 results on
  8 English and Tamil questions over 20,373 vectors.
- **Documents:** median cosine 0.997 over 300.
- **Recall eval** over 15,682 entries: equal to before.
- **Embedder down:** search falls back to structural + keyword results; the embedding stage
  retries and then fails the entry so the user can retry it. Both services recover on their own
  when the embedder returns.

A later load test (50 simulated users) showed RAM was no longer the limit. Search p95 was
under 1 s up to 25 users. The bottleneck had moved to pipeline throughput, which is a different
problem.

## Results from this repo's demo (measured on my laptop)

**Machine:** AMD Ryzen 5 5500U (6 cores / 12 threads), 16 GB RAM, Windows 11, Docker Desktop
29.10.1 (WSL2). Both the TEI container and the benchmark container are capped at **2 CPUs**
to look like the production VM. Same int8 model file on both paths. One call at a time.
Run with `./run-bench.sh --n 60`.

| | in-process ONNX, 2 threads | in-process ONNX, default threads | TEI over HTTP |
|---|---|---|---|
| one question, median / p95 | 18 / 29 ms | 205 / 309 ms | 34 / 57 ms |
| 512-token document, median / p95 | 712 / 967 ms | 5,226 / 6,127 ms | 815 / 984 ms |
| RAM | **+454 MiB per process** that loads it | +456 MiB | **460 MiB once**, shared; client process 50 MiB |

| Parity and the pooling trap | min | median |
|---|---|---|
| TEI vs in-process, questions (cosine) | 0.9985 | 0.9996 |
| TEI vs in-process, documents (cosine) | 0.9964 | 0.9975 |
| mean-pooled vs **CLS**-pooled, same model, same text | 0.8758 | 0.8820 |

What I read from this, honestly:

- **The win is memory, not raw speed.** A well-tuned in-process model (2 threads) is as fast as
  TEI, even a little faster for single questions, because it skips the HTTP hop. What it can't do
  is share: every process that loads it pays ~450 MiB.
- **The default thread setting is the trap.** onnxruntime sizes its thread pool from the *host's*
  cores, not the container's CPU cap. In a 2-CPU container on a 12-thread host it oversubscribes
  and becomes **7–11x slower**. In LifeTrail that was the in-process baseline, which is why TEI
  looked ~5x faster there. TEI's equivalent knob (`RAYON_NUM_THREADS=2`) is set once, in one place.
- **Pooling matters a lot.** A CLS-pooled vector is only ~0.88 similar to the mean-pooled one for
  the same text. That is close enough to *look* like it works, and far enough to rank results
  differently against vectors stored with mean pooling.

## Gotchas

1. **e5 needs mean pooling; TEI would default to CLS here.** The model folder has no
   sentence-transformers pooling config, so TEI falls back to CLS. Without `--pooling mean`
   every new vector would quietly disagree with the stored ones (see the 0.88 above).
2. **The "query: " / "passage: " prefixes are part of the model.** e5 was trained with them, and
   leaving them off costs recall. I kept them, plus Unicode NFC and zero-width-character cleanup,
   **in the client**, so the in-process path and TEI receive byte-identical text. Tamil has two
   encodings for some vowel signs, and NFC folds them so a word typed on two keyboards matches.
3. **Serve the exact same file.** Pointed at the Xenova repo directly, TEI loads its fp32
   `model.onnx` (measured at about twice the RAM). `embedder/fetch-model.sh` places
   the int8 `model_quantized.onnx` where TEI looks, with pinned revisions and checksums. Same
   bytes meant **no re-embedding**.
4. **One vector collection per model.** Vectors from two models are not comparable, so the
   collection name is tied to the model. Switching models starts an empty collection that a
   backfill fills; the two never mix.
5. **TEI's CPU ONNX backend takes at most 8 inputs per request.** The client splits batches.
   `--max-batch-tokens 4096` (8 x 512) also bounds peak memory (~600–710 MiB at a full batch).
6. **Fail fast when it's down.** My first demo client retried a dead embedder for ~20 s (slow DNS
   failures x 4 attempts). A total time budget per call fixed it: search now answers 503 in ~4.5 s
   and recovers by itself when the embedder returns. In LifeTrail, search drops to keyword +
   structural results instead of failing.

## Run the demo

Needs Docker with Compose. First start downloads the TEI image (~1 GB) and the model (~130 MB).

```bash
docker compose up -d embedder           # model download + TEI
docker compose up -d search             # FastAPI search API on 127.0.0.1:8000
curl "http://127.0.0.1:8000/search?q=it%20is%20raining%20a%20lot&k=3"
./run-bench.sh --n 60                   # in-process vs TEI, plus TEI's RAM from docker stats
docker compose run --rm demo python bench.py --threads 0   # the oversubscribed default
docker compose down -v                  # stop and delete volumes
```

An English question finds Tamil text. From the run above, `q=it is raining a lot` ranks first
*சென்னையில் இன்று காலை முதல் கனமழை பெய்து வருகிறது* ("heavy rain in Chennai since this morning"),
score 0.84. It is a small model, though: a Tamil query with a different word for "interview"
missed the matching Tamil sentence in this tiny sample set.

Unit tests for the client (no server needed, fake TEI via `httpx.MockTransport`):

```bash
docker compose run --rm --no-deps -v "$PWD/demo:/app" demo sh -c "pip install -q -r requirements-dev.txt && pytest -q"
```

### Files

| Path | What |
|---|---|
| `docker-compose.yml` | `embedder-init` (pinned download), `embedder` (TEI), `search` (API), `demo` (benchmark) |
| `embedder/fetch-model.sh` | Puts the exact int8 file where TEI expects it; revisions + sha256 pinned |
| `demo/embed_client.py` | Async client: e5 prefixes, NFC, batching by 8, retry with backoff, total time budget |
| `demo/inprocess.py` | The "before" path: onnxruntime + mean pooling by hand (and CLS, to show the trap) |
| `demo/app.py` | FastAPI: `POST /documents`, `GET /search` over an embedded Chroma |
| `demo/bench.py`, `run-bench.sh` | Latency, RAM, parity and pooling comparison |
| `demo/test_embed_client.py` | Client unit tests |

The demo client is a clean, generic rewrite of the pattern used in LifeTrail (whose services call
TEI through a small synchronous client); it is not production code copied out.

## What I'd do next

- **Re-check parity on every TEI upgrade.** Pin the image digest. Before bumping it, run the recall
  eval and the top-10 overlap check (must stay 10/10).
- **Concurrency, not raw speed, is the next search limit.** At 50 simulated users search p95 hit
  4.4 s on a laptop. The levers are TEI's batching, a second replica, or a bigger box, decided
  from load-test numbers rather than guessed.
- **Metrics.** TEI can export Prometheus metrics; wiring queue time and batch size into the
  existing memory alarm would show saturation before users feel it.
- **A better model only with an eval.** e5-small was chosen over all-MiniLM because it reads Tamil
  (precision@5 on Tamil questions 0.10 -> 0.51 in my eval). A larger model is now a one-container
  change, but it gets its own collection, a backfill, and the same eval first.

## License and credits

- This repo: [MIT](LICENSE), © 2026 Karthik Venugopal.
- [text-embeddings-inference](https://github.com/huggingface/text-embeddings-inference):
  © Hugging Face, Apache-2.0. Used as a published container image; not modified, not vendored.
- [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small): intfloat, MIT.
  int8 ONNX export: [Xenova/multilingual-e5-small](https://huggingface.co/Xenova/multilingual-e5-small).
- [ChromaDB](https://github.com/chroma-core/chroma), [onnxruntime](https://github.com/microsoft/onnxruntime),
  [FastAPI](https://github.com/fastapi/fastapi), [httpx](https://github.com/encode/httpx): their own licenses.
