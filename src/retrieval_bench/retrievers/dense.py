"""Dense bi-encoder retrieval with exact cosine search, in plain PyTorch."""

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from retrieval_bench.config import DenseConfig
from retrieval_bench.retrievers.base import (
    Ranking,
    Retriever,
    check_corpus,
    corpus_fingerprint,
    doc_id_ranks,
    doc_ids_bytes,
    top_k_positions,
)
from retrieval_bench.retrievers.torch_utils import (
    autocast,
    peak_vram_bytes,
    reset_peak_vram,
    resolve_device,
    synchronize,
)

_EMBEDDINGS = "embeddings.npy"
_METADATA = "retriever.json"


def pool(
    hidden: torch.Tensor, attention_mask: torch.Tensor, mode: Literal["cls", "mean"]
) -> torch.Tensor:
    """Reduce (batch, tokens, dim) hidden states to one float32 vector per text.

    ``cls`` takes the first token, which assumes right padding.
    """
    hidden = hidden.float()
    if mode == "cls":
        return hidden[:, 0]
    if mode == "mean":
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    raise ValueError(f"unknown pooling mode {mode!r}")


def l2_normalize(vectors: torch.Tensor) -> torch.Tensor:
    """Scale rows to unit length. A zero row stays zero instead of becoming NaN.

    The cast matters: ``eps`` underflows to 0 in float16.
    """
    return torch.nn.functional.normalize(vectors.float(), p=2, dim=-1, eps=1e-12)


class TextEncoder:
    """Turns texts into L2-normalized float32 embeddings."""

    def __init__(self, model: Any, tokenizer: Any, config: DenseConfig, device: torch.device):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.config = config
        self.device = device

    @classmethod
    def from_config(cls, config: DenseConfig, device: torch.device | None = None) -> Self:
        tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision)
        model = AutoModel.from_pretrained(
            config.model, revision=config.revision, dtype=torch.float32, use_safetensors=True
        )
        return cls(model, tokenizer, config, device or resolve_device())

    @torch.inference_mode()
    def encode(self, texts: Sequence[str], show_progress: bool = False) -> torch.Tensor:
        """Embeddings on the encoder's device, in input order.

        Batches are formed by token length, longest first, so that little padding is computed
        and an out-of-memory error shows up in the first batch.
        """
        if not texts:
            raise ValueError("no texts to encode")
        token_ids = self.tokenizer(
            list(texts), truncation=True, max_length=self.config.max_length, padding=False
        )["input_ids"]
        order = sorted(range(len(texts)), key=lambda i: -len(token_ids[i]))
        chunks = []
        for start in tqdm(
            range(0, len(order), self.config.batch_size), desc="encode", disable=not show_progress
        ):
            batch_ids = [token_ids[i] for i in order[start : start + self.config.batch_size]]
            batch = self.tokenizer.pad({"input_ids": batch_ids}, return_tensors="pt").to(
                self.device
            )
            with autocast(self.device, self.config.fp16):
                hidden = self.model(**batch).last_hidden_state
            chunks.append(l2_normalize(pool(hidden, batch["attention_mask"], self.config.pooling)))

        embeddings = torch.cat(chunks)[torch.tensor(order, device=self.device).argsort()]
        if not torch.isfinite(embeddings).all():
            raise FloatingPointError("the model produced non-finite embeddings")
        return embeddings

    def encode_query(self, query: str) -> torch.Tensor:
        return self.encode([self.config.query_prefix + query])[0]


class DenseRetriever(Retriever):
    """Exact cosine search over all document embeddings, held as float32 on the encoder's device.

    Queries are encoded one at a time, also in ``retrieve_batch``, so a ranking never depends on
    which other queries it was padded with. Ties are broken by doc_id. Documents without text
    are embedded like any other, from their special tokens alone.
    """

    def __init__(self, encoder: TextEncoder) -> None:
        self.encoder = encoder
        self.fingerprint: str | None = None
        self.build_seconds: float | None = None
        self.build_peak_vram_bytes: int | None = None
        self._embeddings: torch.Tensor | None = None
        self._doc_ids: list[str] = []
        self._tie_rank = np.empty(0, dtype=np.int64)

    def _set_doc_ids(self, doc_ids: list[str]) -> None:
        self._doc_ids = doc_ids
        self._tie_rank = doc_id_ranks(doc_ids)

    def index(
        self, doc_ids: Sequence[str], texts: Sequence[str], show_progress: bool = False
    ) -> None:
        check_corpus(doc_ids, texts)
        device = self.encoder.device
        reset_peak_vram(device)
        synchronize(device)
        start = time.perf_counter()
        self._embeddings = self.encoder.encode(texts, show_progress)
        synchronize(device)
        self.build_seconds = time.perf_counter() - start
        self.build_peak_vram_bytes = peak_vram_bytes(device)
        self._set_doc_ids(list(doc_ids))
        self.fingerprint = corpus_fingerprint(doc_ids, texts)

    def _require_index(self) -> torch.Tensor:
        if self._embeddings is None:
            raise RuntimeError("no index: call index() or load() first")
        return self._embeddings

    @torch.inference_mode()
    def retrieve(self, query: str, k: int) -> Ranking:
        embeddings = self._require_index()
        scores = (embeddings @ self.encoder.encode_query(query)).cpu().numpy()
        best = top_k_positions(scores, k, self._tie_rank)
        return [(self._doc_ids[i], float(scores[i])) for i in best]

    def save(self, directory: Path) -> None:
        embeddings = self._require_index()
        directory.mkdir(parents=True, exist_ok=True)
        metadata = directory / _METADATA
        # Written last, so an interrupted save is not mistaken for a usable index.
        metadata.unlink(missing_ok=True)
        np.save(directory / _EMBEDDINGS, embeddings.cpu().numpy())
        content = {
            "config": self.encoder.config.model_dump(),
            "fingerprint": self.fingerprint,
            "build_device": self.encoder.device.type,
            "build_seconds": self.build_seconds,
            "build_peak_vram_bytes": self.build_peak_vram_bytes,
            "doc_ids": self._doc_ids,
        }
        metadata.write_text(json.dumps(content), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, encoder: TextEncoder | None = None) -> Self:
        """Restore an index. The encoder defaults to the model the index was built with."""
        content = json.loads((directory / _METADATA).read_text(encoding="utf-8"))
        config = DenseConfig.model_validate(content["config"])
        if encoder is None:
            encoder = TextEncoder.from_config(config)
        elif encoder.config != config:
            raise ValueError("the encoder's configuration differs from the saved index")
        retriever = cls(encoder)
        retriever._embeddings = torch.from_numpy(np.load(directory / _EMBEDDINGS)).to(
            encoder.device
        )
        retriever._set_doc_ids(content["doc_ids"])
        retriever.fingerprint = content["fingerprint"]
        retriever.build_seconds = content["build_seconds"]
        retriever.build_peak_vram_bytes = content["build_peak_vram_bytes"]
        return retriever

    @staticmethod
    def is_current(directory: Path, config: DenseConfig, fingerprint: str) -> bool:
        """Whether a saved index matches this configuration and corpus."""
        metadata = directory / _METADATA
        if not metadata.exists():
            return False
        content = json.loads(metadata.read_text(encoding="utf-8"))
        return content["config"] == config.model_dump() and content["fingerprint"] == fingerprint

    def memory_footprint_bytes(self) -> int:
        """Embeddings (in VRAM on a GPU) and doc_ids. Excludes the model weights."""
        return self._require_index().nbytes + doc_ids_bytes(self._doc_ids) + self._tie_rank.nbytes
