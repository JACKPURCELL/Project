"""BLAIR retriever for Amazon-C4.

BLAIR is the retriever Amazon-C4 was introduced with (same lab, "Bridging Language and Items for
Retrieval and Recommendation") and the one Rec-R1 reports on, so evaluating C4 through it is what
puts our numbers in the same coordinate system as theirs. It is also the reason their review-style
rewrite works: BLAIR is pretrained to align *review* language with *item metadata*, an inductive
bias Qwen3-Embedding-4B does not have — measured here, review-register rewriting cost more than
half of NDCG@10 under Qwen3 (0.1137 raw -> 0.0493).

Usage follows the model card exactly: CLS-token pooling, L2 normalisation, max_length 512, and no
query/document prefixes — queries and item text are encoded identically. Getting any of these
wrong produces vectors that are silently wrong rather than an error.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

MODEL_NAME = os.environ.get("BLAIR_MODEL", "hyp1231/blair-roberta-base")
DEFAULT_CACHE = "/home/ubuntu/Project/data/processed/c4_blair_roberta_base"
MAX_LEN = 512


def cache_root(cache_dir: str | None = None) -> Path:
    return Path(cache_dir or os.environ.get("C4_BLAIR_CACHE", DEFAULT_CACHE))


class BlairEncoder:
    """In-process encoder. Unlike the Qwen retriever there is no server: BLAIR is roberta-base
    sized, so each reward worker holding its own copy is cheaper than an HTTP hop."""

    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None,
                 dtype: str = "float32") -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        # This has to survive two transformers generations (4.56 in `verl_old`, where training
        # runs; 5.13 in `verl2`, where analysis runs) AND the reward workers being Ray actors
        # inside a trainer that sets torch's default device to meta while it builds the
        # FSDP-sharded policy. Under that default, 4.56's `from_pretrained` either returns weights
        # on meta or raises `NotImplementedError: Cannot copy out of meta tensor` from inside
        # itself — so the fast path is attempted, ANY failure is swallowed, and `_materialise`
        # (which touches neither accelerate nor the default device) is the guaranteed path.
        td = getattr(torch, dtype)
        self.model = None
        for kw in ({"dtype": td, "low_cpu_mem_usage": False},
                   {"torch_dtype": td, "low_cpu_mem_usage": False},
                   {"torch_dtype": td}):
            try:
                with torch.device(self.device):
                    self.model = AutoModel.from_pretrained(model_name, **kw)
                break
            except Exception:  # noqa: BLE001 — every failure mode falls through to _materialise
                self.model = None

        if self.model is None or any(p.device.type == "meta" for p in self.model.parameters()):
            self.model = self._materialise(model_name, td)

        meta = [n for n, p in self.model.named_parameters() if p.device.type == "meta"]
        if meta:
            raise RuntimeError(
                f"{model_name} loaded with {len(meta)} parameters still on meta "
                f"(first: {meta[0]}). Loading must materialise weights, not defer them.")
        self.model = self.model.to(device=self.device, dtype=td).eval()

    def _materialise(self, model_name: str, td):
        """Build the module from its config on real storage, then copy the checkpoint into it.

        Not `to_empty()` + `assign=True`: that leaves non-persistent buffers as uninitialised
        memory, and RoBERTa's `position_ids` buffer is one — the embedding lookup then indexes with
        garbage and raises `IndexError: index out of range in self`. `from_config` runs the
        module's own constructor, so buffers are correct, and a plain `load_state_dict` copies the
        real weights over the randomly initialised ones. Neither step goes through accelerate.
        """
        import glob
        import os

        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel
        torch = self.torch

        d = snapshot_download(model_name, allow_patterns=["*.safetensors", "*.json", "*.txt"])
        sd: dict = {}
        for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            sd.update(load_file(f))
        if not sd:
            raise RuntimeError(f"no safetensors found for {model_name} under {d}")

        cfg = AutoConfig.from_pretrained(model_name)
        with torch.device(self.device):
            model = AutoModel.from_config(cfg)

        # Even `from_config` under a device context comes back on meta inside the trainer's Ray
        # actors: accelerate patches `register_parameter` globally, which torch's device mode does
        # not override. So swap the meta storage out by hand — this depends on no context at all.
        # `.to()` cannot be used for this (that is what raises), and `to_empty()` cannot either
        # (it wipes non-persistent buffers such as RoBERTa's `position_ids`, after which the
        # embedding lookup indexes with garbage).
        for mod in model.modules():
            for n, p in list(mod._parameters.items()):
                if p is not None and p.device.type == "meta":
                    mod._parameters[n] = torch.nn.Parameter(
                        torch.empty(p.shape, dtype=td, device=self.device), requires_grad=False)
            for n, b in list(mod._buffers.items()):
                if b is not None and b.device.type == "meta":
                    mod._buffers[n] = torch.zeros(b.shape, dtype=b.dtype, device=self.device)

        # An AutoModel over a masked-LM checkpoint may carry a "roberta." prefix its keys lack;
        # try both orientations rather than silently copying nothing.
        best, best_missing = None, None
        for strip in ("", "roberta."):
            cand = {(k[len(strip):] if strip and k.startswith(strip) else k): v.to(td)
                    for k, v in sd.items()}
            missing, _ = model.load_state_dict(cand, strict=False)
            if best_missing is None or len(missing) < len(best_missing):
                best, best_missing = strip, missing
            if not missing:
                break
        if best_missing:
            raise RuntimeError(
                f"{model_name}: {len(best_missing)} parameters had no checkpoint tensor "
                f"(prefix='{best}', first: {best_missing[0]})")

        # Non-persistent buffers are absent from the checkpoint, so anything zeroed above stays
        # wrong. RoBERTa's `position_ids` must be an arange; leaving it zeroed makes every token
        # read position 0 and silently destroys the embedding rather than raising.
        for mod in model.modules():
            for n, b in list(mod._buffers.items()):
                if b is not None and n.endswith("position_ids"):
                    mod._buffers[n] = torch.arange(
                        b.shape[-1], device=self.device).expand(b.shape).clone()
        return model

    @property
    def dim(self) -> int:
        return int(self.model.config.hidden_size)

    def encode(self, texts: list[str], batch: int = 256) -> np.ndarray:
        torch = self.torch
        out = []
        # The device context covers tokenisation too, not just the forward pass: inside the
        # trainer's Ray workers torch's default device is meta, and `return_tensors="pt"` builds
        # the input ids on that default before the model ever sees them.
        with torch.no_grad(), torch.device(self.device):
            for i in range(0, len(texts), batch):
                inp = self.tok(texts[i:i + batch], padding=True, truncation=True,
                               max_length=MAX_LEN, return_tensors="pt").to(self.device)
                e = self.model(**inp, return_dict=True).last_hidden_state[:, 0]
                e = e / e.norm(dim=1, keepdim=True)
                out.append(e.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)


class BlairCatalog:
    """The 1M item index, memory-mapped. float32 throughout: at 768 dims the whole index is 3.1 GB,
    so there is no reason to pay the fp16 penalty that made the Qwen index 84x slower to score."""

    def __init__(self, cache_dir: str | None = None) -> None:
        path = cache_root(cache_dir)
        self.embeddings = np.load(path / "item_embeddings.npy", mmap_mode="r")
        ids = np.load(path / "item_ids.npy", allow_pickle=False)
        self.item_ids = [str(x) for x in ids.tolist()]
        self.index_of = {pid: i for i, pid in enumerate(self.item_ids)}

    def rows_for(self, product_ids: list[str]) -> np.ndarray:
        rows = [self.index_of[str(p)] for p in product_ids if str(p) in self.index_of]
        return np.asarray(rows, dtype=np.int64)

    def scores(self, query_vector: np.ndarray) -> np.ndarray:
        return np.asarray(self.embeddings @ np.asarray(query_vector, dtype=np.float32),
                          dtype=np.float32)
