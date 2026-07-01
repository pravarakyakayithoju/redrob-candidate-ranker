"""
Local embedding model. No network calls at ranking time -- the model weights
are downloaded once (during setup / precompute, which has no time limit) and
cached locally by sentence-transformers/huggingface_hub. rank.py itself never
touches the network.

Model choice: BAAI/bge-small-en-v1.5 -- 33M params, CPU-friendly, strong for
short professional-text semantic similarity. Swap via --model if you want to
try all-MiniLM-L6-v2 (faster, slightly weaker) or bge-base (slower, stronger).

IMPORTANT: run this ONCE on a machine with internet access before your first
precompute run, so weights get cached under ~/.cache/huggingface/:
    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
After that, everything works fully offline. If no internet is ever available,
a TF-IDF+SVD fallback kicks in automatically -- strictly worse semantically,
but keeps the pipeline runnable end-to-end for dev/testing. Do NOT submit on
the fallback; use the real model on your dev machine.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class LocalEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, fallback_state_path=None):
        self.backend = "sbert"
        self.fallback_state_path = fallback_state_path
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name, device="cpu")
        except Exception as e:
            print(f"[embeddings] WARNING: could not load '{model_name}' ({e}). "
                  f"Falling back to local TF-IDF+SVD embedder (offline dev/testing only).")
            self.backend = "tfidf"
            self.model = None
            if fallback_state_path and Path(fallback_state_path).exists():
                import pickle
                with open(fallback_state_path, "rb") as f:
                    state = pickle.load(f)
                self._vectorizer, self._svd = state["vectorizer"], state["svd"]

    def encode(self, texts: list[str], batch_size: int = 64, normalize: bool = True) -> np.ndarray:
        if self.backend == "sbert":
            return self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=len(texts) > 500,
                normalize_embeddings=normalize,
                convert_to_numpy=True,
            )
        return self._encode_tfidf(texts, normalize=normalize)

    # --- offline fallback, no network / no model download required ---------
    def _encode_tfidf(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD

        if not hasattr(self, "_vectorizer"):
            self._vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")
            self._svd = TruncatedSVD(n_components=min(256, max(2, len(texts) - 1)))
            X = self._vectorizer.fit_transform(texts)
            emb = self._svd.fit_transform(X)
            if self.fallback_state_path:
                import pickle
                with open(self.fallback_state_path, "wb") as f:
                    pickle.dump({"vectorizer": self._vectorizer, "svd": self._svd}, f)
        else:
            X = self._vectorizer.transform(texts)
            emb = self._svd.transform(X)

        emb = emb.astype(np.float32)
        if normalize:
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            emb = emb / norms
        return emb
