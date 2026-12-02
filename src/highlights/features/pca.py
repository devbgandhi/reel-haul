"""SoccerNet's fitted PCA (2048 -> 512 dims), converted once from pickle to a safe .npz.

Why this file exists
--------------------
The training features are ``ResNet-152 avg_pool (2048-d) -> subtract average -> PCA -> 512-d``,
with an average vector and a PCA that SoccerNet fitted on their 500 games. To run on a new
video we must apply *the same* average and PCA. Fitting our own PCA on our own video would
put our 512 numbers in a completely different coordinate system, and the model would read
garbage. Example: dimension 0 in SoccerNet's space might roughly mean "how much green
pitch is visible". In a freshly fitted PCA, dimension 0 could mean something else entirely.

The official files are Python pickles (``pca_512_TF2.pkl``, ``average_512_TF2.pkl``) in the
sn-spotting repo. Loading a pickle can execute arbitrary code, so we:
1. unpickle with an allowlist that only permits numpy arrays and the sklearn PCA class
   (replaced by a plain stub, so scikit-learn isn't even needed), then
2. save the numbers as a plain ``.npz``. The app only ever loads the ``.npz``.

    python -m highlights.features.pca --config configs/spotting.yaml   # = make pca
"""

from __future__ import annotations

import argparse
import importlib
import pickle
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from highlights.config import load_config


class _PCAState:
    """Stand-in for ``sklearn.decomposition.PCA``: just receives its attributes."""


# (module, name) pairs the official pickles are allowed to reference. Anything else,
# e.g. ("os", "system"), raises instead of running.
_ALLOWED = {
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("sklearn.decomposition._pca", "PCA"),
}


class SafeUnpickler(pickle.Unpickler):
    """Unpickler that only resolves the globals in ``_ALLOWED``."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"Refusing to load {module}.{name} from pickle")
        if module == "sklearn.decomposition._pca":
            return _PCAState
        if module.startswith("numpy.core"):  # pickled with numpy 1.x; numpy 2 renamed it
            module = module.replace("numpy.core", "numpy._core", 1)
        return getattr(importlib.import_module(module), name)


def safe_load_pickle(path: str | Path) -> Any:
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()


@dataclass(frozen=True)
class PCAReducer:
    """``x (N, 2048) -> (x - average - mean) @ components.T -> (N, 512)``.

    That's exactly what sn-spotting does: ``feat = feat - average`` then
    ``pca.transform(feat)``, and sklearn's ``transform`` is ``(X - mean_) @ components_.T``
    (divided by sqrt(explained_variance_) if ``whiten``).
    """

    average: np.ndarray  # (2048,) SoccerNet's average_512_TF2
    mean: np.ndarray  # (2048,) pca.mean_
    components: np.ndarray  # (512, 2048) pca.components_
    explained_variance: np.ndarray  # (512,) variance of each output dim on SoccerNet
    whiten: bool

    def transform(self, x: np.ndarray) -> np.ndarray:
        out = (x - self.average - self.mean) @ self.components.T
        if self.whiten:
            out = out / np.sqrt(self.explained_variance)
        return out.astype(np.float32)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, average=self.average, mean=self.mean, components=self.components,
                 explained_variance=self.explained_variance, whiten=np.array(self.whiten))

    @classmethod
    def load(cls, path: str | Path) -> PCAReducer:
        with np.load(path, allow_pickle=False) as z:  # plain arrays only, no code
            return cls(z["average"], z["mean"], z["components"], z["explained_variance"],
                       bool(z["whiten"]))


def from_official_pickles(pca_pkl: str | Path, average_pkl: str | Path) -> PCAReducer:
    """Read sn-spotting's two pickles through the allowlist unpickler."""
    pca = safe_load_pickle(pca_pkl)
    average = np.asarray(safe_load_pickle(average_pkl), dtype=np.float64).reshape(-1)
    s = pca.__dict__
    return PCAReducer(
        average=average,
        mean=np.asarray(s["mean_"], dtype=np.float64),
        components=np.asarray(s["components_"], dtype=np.float64),
        explained_variance=np.asarray(s["explained_variance_"], dtype=np.float64),
        whiten=bool(s.get("whiten", False)),
    )


def ensure_pca(cfg: dict[str, Any]) -> PCAReducer:
    """Load the .npz, downloading and converting the official pickles first if needed."""
    ext = cfg["features"]["extractor"]
    npz = Path(ext["pca_file"])
    if not npz.exists():
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for key in ("pca_url", "average_url"):
                dst = Path(tmp) / Path(ext[key]).name
                urllib.request.urlretrieve(ext[key], dst)  # noqa: S310 (fixed https URL)
                paths.append(dst)
            from_official_pickles(*paths).save(npz)
    return PCAReducer.load(npz)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/spotting.yaml")
    reducer = ensure_pca(load_config(p.parse_args().config))
    print(f"PCA ready: {reducer.components.shape[1]} -> {reducer.components.shape[0]} dims, "
          f"whiten={reducer.whiten}")


if __name__ == "__main__":
    main()
