"""
The "before" path: the same int8 e5-small file loaded inside the Python
process with onnxruntime, mean-pooled and L2-normalised by hand. Every
service that did this held its own copy of the model in RAM.
"""

from __future__ import annotations

import os

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from embed_client import normalize_text


class InProcessE5:
    MAX_TOKENS = 512

    def __init__(self, model_dir: str, threads: int = 2):
        self._tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self._tok.enable_truncation(max_length=self.MAX_TOKENS)
        pad = self._tok.token_to_id("<pad>")
        self._tok.enable_padding(pad_id=pad if pad is not None else 0)
        opts = ort.SessionOptions()
        # Without this ORT starts one thread per HOST core and oversubscribes a
        # CPU-capped container, which made it look several times slower.
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(
            os.path.join(model_dir, "onnx", "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._sess.get_inputs()}

    def query(self, text: str, pooling: str = "mean") -> list[float]:
        return self._embed(["query: " + normalize_text(text)], pooling)[0]

    def passages(self, texts: list[str], pooling: str = "mean") -> list[list[float]]:
        return self._embed(["passage: " + normalize_text(t) for t in texts], pooling)

    def _embed(self, texts: list[str], pooling: str) -> list[list[float]]:
        enc = self._tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self._sess.run(None, feed)[0]
        if pooling == "cls":  # what TEI would do without --pooling mean
            pooled = hidden[:, 0, :]
        else:
            w = mask[..., None].astype(np.float32)
            pooled = (hidden * w).sum(axis=1) / np.clip(w.sum(axis=1), 1e-9, None)
        pooled = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled.astype(np.float32).tolist()
