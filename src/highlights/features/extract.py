"""Raw video -> 2 fps frames -> ResNet-152 -> SoccerNet's fitted PCA (512 dims).

Must match SoccerNet's extraction exactly (backbone, fps, preprocessing, PCA + mean pickles),
otherwise the model silently produces garbage. Reuse the sn-spotting extractor."""

from __future__ import annotations

# TODO: implement (see CLAUDE.md build order).
