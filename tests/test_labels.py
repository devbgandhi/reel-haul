import json

from highlights.data.labels import CLASS_TO_IDX, CLASSES_V2, load_labels, parse_game_time


def test_seventeen_classes() -> None:
    assert len(CLASSES_V2) == 17
    assert CLASS_TO_IDX["Goal"] == 2


def test_parse_game_time() -> None:
    assert parse_game_time("1 - 13:10") == (1, 790)
    assert parse_game_time("2 - 00:05") == (2, 5)


def test_load_labels_sorts_and_skips_unknown(tmp_path) -> None:
    labels = {
        "annotations": [
            {"gameTime": "2 - 01:00", "label": "Goal", "position": "60000",
             "visibility": "visible"},
            {"gameTime": "1 - 13:10", "label": "Corner", "position": "790500",
             "visibility": "not shown"},
            {"gameTime": "1 - 02:00", "label": "Not a class", "position": "120000"},
        ]
    }
    path = tmp_path / "Labels-v2.json"
    path.write_text(json.dumps(labels))

    events = load_labels(path)

    assert [(e.half, e.label) for e in events] == [(1, "Corner"), (2, "Goal")]
    assert events[0].seconds == 790.5
    assert events[0].visible is False
