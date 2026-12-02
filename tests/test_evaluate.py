import json

import numpy as np

from highlights.data.dataset import make_synthetic_halves
from highlights.evaluate import detections_to_json, official_average_map, results_markdown
from highlights.postprocess import Detection


def _perfect_predictions(halves):
    """One detection exactly on each ground-truth event, confidence 1."""
    return {
        h.name: [Detection(e.half, e.seconds, e.class_idx, e.label, 1.0) for e in h.events]
        for h in halves
    }


def test_prediction_json_matches_official_format() -> None:
    d = Detection(half=2, seconds=790.5, class_idx=2, label="Goal", confidence=0.9)
    pred = detections_to_json("game", [d])["predictions"][0]
    assert pred == {"gameTime": "2 - 13:10", "label": "Goal", "position": "790500",
                    "half": "2", "confidence": "0.9"}


def test_perfect_predictions_score_high_and_empty_score_zero() -> None:
    halves = make_synthetic_halves(num_halves=2, num_frames=200, dim=8, events_per_half=4)
    perfect = official_average_map(halves, _perfect_predictions(halves), ("tight",))
    empty = official_average_map(halves, {}, ("tight",))
    # Classes absent from the labels score 0 in the official code, so a perfect run on
    # a few classes is < 1 overall. Per-class AP for the classes present must be 1.
    present = {e.class_idx for h in halves for e in h.events}
    per_class = np.array(perfect["tight"]["a_mAP_per_class"])
    assert np.allclose(per_class[list(present)], 1.0)
    assert perfect["tight"]["a_mAP"] > empty["tight"]["a_mAP"]
    assert empty["tight"]["a_mAP"] == 0.0


def test_results_markdown_has_all_classes() -> None:
    res = {"loose": {"a_mAP": 0.5, "a_mAP_per_class": [0.5] * 17}}
    md = results_markdown(res, "test", 100, {"Goal"})
    assert "| loose | 50.00 |" in md
    assert "**Goal**" in md and "Throw-in" in md
    json.dumps(res)  # results must stay JSON-serialisable for metrics_<split>.json
