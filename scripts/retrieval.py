"""CLIP-based trajectory retrieval for CoMEM (Qwen3-VL integration).

Mirrors CoMEM's `memory/experience_memory.py` retrieval, but:
  * uses `transformers.CLIPModel` (not the openai `clip` pip package),
  * prefers a FAISS `IndexFlatIP`, falling back to a numpy normalized inner-product
    index when faiss is unavailable (semantically identical: cosine over L2-normalized
    vectors), so the pipeline runs without installing faiss.

Retrieval key = task description text (one vector per trajectory), top-3 by cosine.
"""
from __future__ import annotations

import json
import os
from typing import List, Optional, Sequence

import numpy as np

try:
    import faiss  # type: ignore

    _HAS_FAISS = True
except Exception:  # pragma: no cover - faiss optional
    faiss = None
    _HAS_FAISS = False


DEFAULT_CLIP = os.environ.get("COMEM_CLIP_MODEL", "openai/clip-vit-base-patch32")


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype("float32")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class CLIPTextEncoder:
    """Text embedding via transformers.CLIPModel.get_text_features."""

    def __init__(self, model_name: str = DEFAULT_CLIP, device: Optional[str] = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # force safetensors: transformers>=5 refuses torch.load(.bin) under torch<2.6 (CVE-2025-32434)
        self.model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self._torch = torch

    def encode(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        embs = []
        for i in range(0, len(texts), batch_size):
            chunk = list(texts[i : i + batch_size])
            inputs = self.processor(
                text=chunk, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)
            with self._torch.no_grad():
                out = self.model.get_text_features(**inputs)
            if self._torch.is_tensor(out):
                feats = out
            else:
                # tf>=5 returns BaseModelOutputWithPooling: project pooled output to CLIP space
                feats = getattr(out, "text_embeds", None)
                if feats is None:
                    pooled = out.pooler_output
                    proj = getattr(self.model, "text_projection", None)
                    feats = proj(pooled) if proj is not None else pooled
            embs.append(feats.detach().cpu().numpy())
        return np.concatenate(embs, axis=0)


class CLIPEncoder:
    """Unified CLIP encoder: text / image / multimodal(concat), mirroring CoMEM's
    `memory/help_functions.py` (CLIPMultimodalSimilarity) but with a mobile-friendly
    image preprocessing option.

    Official CoMEM multimodal key/query = concat([get_text_features(text),
    get_image_features(image)], axis=1) -> 512+512=1024, then L2-normalized.
    Image is the FIRST screenshot of a trajectory (key) / current observation (query).
    """

    def __init__(self, model_name: str = DEFAULT_CLIP, device: Optional[str] = None,
                 image_preprocess: str = "pad_square"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self._torch = torch
        # "clip_default" = official (short-side resize + center-crop, lossy on tall screens)
        # "pad_square"   = letterbox to square then 224x224 (preserves full mobile UI)
        self.image_preprocess = image_preprocess

    def _as_tensor(self, out, kind: str):
        """tf>=5 returns BaseModelOutputWithPooling; extract the projected embed."""
        if self._torch.is_tensor(out):
            return out
        key = "text_embeds" if kind == "text" else "image_embeds"
        feats = getattr(out, key, None)
        if feats is not None:
            return feats
        pooled = out.pooler_output
        proj = getattr(self.model, "text_projection" if kind == "text" else "visual_projection", None)
        # some tf versions already return the projected embedding in pooler_output;
        # only re-project when the dim matches the projection's input dim.
        if proj is not None and pooled.shape[-1] == proj.in_features:
            return proj(pooled)
        return pooled

    def encode_text(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        embs = []
        for i in range(0, len(texts), batch_size):
            chunk = list(texts[i : i + batch_size])
            inputs = self.processor(text=chunk, return_tensors="pt", padding=True, truncation=True).to(self.device)
            with self._torch.no_grad():
                feats = self._as_tensor(self.model.get_text_features(**inputs), "text")
            embs.append(feats.detach().cpu().numpy())
        return np.concatenate(embs, axis=0).astype("float32")

    def _prep_image(self, img):
        from PIL import Image
        if img.mode != "RGB":
            img = img.convert("RGB")
        if self.image_preprocess == "pad_square":
            w, h = img.size
            side = max(w, h)
            canvas = Image.new("RGB", (side, side), (255, 255, 255))
            canvas.paste(img, ((side - w) // 2, (side - h) // 2))
            return canvas.resize((224, 224), Image.BILINEAR)
        return img  # clip_default: let the processor resize+center-crop

    def encode_image(self, images: Sequence, batch_size: int = 64) -> np.ndarray:
        """images: list of PIL.Image (or paths handled by caller). Returns (n, 512)."""
        embs = []
        for i in range(0, len(images), batch_size):
            chunk = [self._prep_image(im) for im in images[i : i + batch_size]]
            inputs = self.processor(images=chunk, return_tensors="pt").to(self.device)
            with self._torch.no_grad():
                feats = self._as_tensor(self.model.get_image_features(**inputs), "image")
            embs.append(feats.detach().cpu().numpy())
        return np.concatenate(embs, axis=0).astype("float32")

    def encode_multimodal(self, texts: Sequence[str], images: Sequence) -> np.ndarray:
        """concat([text_feats, image_feats], axis=1) -> (n, 1024). Mirrors official."""
        t = self.encode_text(texts)
        im = self.encode_image(images)
        return np.concatenate([t, im], axis=1).astype("float32")


class _NumpyIndex:
    """Drop-in for faiss.IndexFlatIP over L2-normalized vectors (cosine)."""

    def __init__(self, dim: int):
        self.dim = dim
        self._vecs = np.zeros((0, dim), dtype="float32")

    @property
    def ntotal(self) -> int:
        return self._vecs.shape[0]

    def add(self, vecs: np.ndarray):
        self._vecs = np.concatenate([self._vecs, vecs.astype("float32")], axis=0)

    def search(self, queries: np.ndarray, k: int):
        sims = queries.astype("float32") @ self._vecs.T          # (nq, ntotal)
        k = min(k, self._vecs.shape[0])
        idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        # sort the top-k per row by score desc
        rows = np.arange(sims.shape[0])[:, None]
        order = np.argsort(-sims[rows, idx], axis=1)
        idx = idx[rows, order]
        scores = sims[rows, idx]
        return scores, idx


class TrajectoryRetriever:
    """In-memory cosine retriever over trajectory task descriptions.

    Stores one embedding per trajectory; `retrieve` returns the metadata of the
    top-k most similar trajectories (excluding an exact self-match by task text).
    """

    def __init__(self, encoder: Optional[CLIPTextEncoder] = None, use_faiss: bool = True):
        self.encoder = encoder
        self.use_faiss = use_faiss and _HAS_FAISS
        self.metas: List[dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self.index = None

    # -- build -----------------------------------------------------------------------
    def build(self, metas: List[dict], embeddings: Optional[np.ndarray] = None, text_key: str = "task_description"):
        """metas: list of trajectory dicts; embeddings optional (else encode text_key)."""
        self.metas = list(metas)
        if embeddings is None:
            if self.encoder is None:
                self.encoder = CLIPTextEncoder()
            texts = [m[text_key] for m in self.metas]
            embeddings = self.encoder.encode(texts)
        self.embeddings = _l2_normalize(np.asarray(embeddings))
        dim = self.embeddings.shape[1]
        if self.use_faiss:
            self.index = faiss.IndexFlatIP(dim)
        else:
            self.index = _NumpyIndex(dim)
        self.index.add(self.embeddings)
        return self

    # -- query -----------------------------------------------------------------------
    def retrieve(self, query_text: str, top_k: int = 3, exclude_exact: bool = True) -> List[dict]:
        if self.index is None or self.index.ntotal == 0:
            return []
        if self.encoder is None:
            self.encoder = CLIPTextEncoder()
        q = _l2_normalize(self.encoder.encode([query_text]))
        # over-fetch so we can drop self-matches and still return top_k
        scores, idx = self.index.search(q, min(top_k + 5, self.index.ntotal))
        results = []
        qnorm = query_text.strip().lower()
        for score, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            meta = self.metas[int(i)]
            if exclude_exact and meta.get("task_description", "").strip().lower() == qnorm:
                continue
            results.append({**meta, "_score": float(score)})
            if len(results) >= top_k:
                break
        return results

    def retrieve_by_vector(self, query_vec: np.ndarray, top_k: int = 3,
                           exclude_key: Optional[str] = None) -> List[dict]:
        """Retrieve by a precomputed query embedding (for image/multimodal modes).

        query_vec: (dim,) or (1, dim) raw vector (will be L2-normalized).
        exclude_key: if given, drop hits whose task_description matches it (self-match).
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        q = _l2_normalize(np.asarray(query_vec, dtype="float32").reshape(1, -1))
        scores, idx = self.index.search(q, min(top_k + 5, self.index.ntotal))
        results = []
        exq = exclude_key.strip().lower() if exclude_key else None
        for score, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            meta = self.metas[int(i)]
            if exq is not None and meta.get("task_description", "").strip().lower() == exq:
                continue
            results.append({**meta, "_score": float(score)})
            if len(results) >= top_k:
                break
        return results

    # -- persistence -----------------------------------------------------------------
    def save(self, path_prefix: str):
        os.makedirs(os.path.dirname(path_prefix) or ".", exist_ok=True)
        np.save(f"{path_prefix}.embeddings.npy", self.embeddings)
        with open(f"{path_prefix}.metas.json", "w", encoding="utf-8") as f:
            json.dump(self.metas, f, ensure_ascii=False)
        # Persist a faiss index too when available (load-time rebuild is also fine).
        if self.use_faiss and self.index is not None:
            faiss.write_index(self.index, f"{path_prefix}.faiss")

    @classmethod
    def load(cls, path_prefix: str, encoder: Optional[CLIPTextEncoder] = None, use_faiss: bool = True):
        embeddings = np.load(f"{path_prefix}.embeddings.npy")
        with open(f"{path_prefix}.metas.json", "r", encoding="utf-8") as f:
            metas = json.load(f)
        r = cls(encoder=encoder, use_faiss=use_faiss)
        faiss_path = f"{path_prefix}.faiss"
        if r.use_faiss and os.path.exists(faiss_path):
            # fast path: read prebuilt faiss index, skip re-add
            r.metas = list(metas)
            r.embeddings = _l2_normalize(np.asarray(embeddings))
            r.index = faiss.read_index(faiss_path)
        else:
            # embeddings already normalized at save time; build re-normalizes (idempotent)
            r.build(metas, embeddings=embeddings)
        return r

    def backend_name(self) -> str:
        return "faiss" if self.use_faiss else "numpy"
