"""Parse SoccerNet Labels-v2.json annotations.

Each annotation looks like:
    {"gameTime": "1 - 13:10", "label": "Goal", "position": "790000",
     "team": "home", "visibility": "visible"}

"1 - 13:10" means: first half, 13 minutes 10 seconds into that half.
"position" is the same moment in milliseconds (790000 ms = 790 s = 13:10).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# The 17 SoccerNet-v2 action classes. The index order matches EVENT_DICTIONARY_V2 in
# the official sn-spotting repo — keeping it identical means our class IDs line up
# with the official evaluation code. VERIFY against the repo before training.
CLASSES_V2: list[str] = [
    "Penalty",
    "Kick-off",
    "Goal",
    "Substitution",
    "Offside",
    "Shots on target",
    "Shots off target",
    "Clearance",
    "Ball out of play",
    "Throw-in",
    "Foul",
    "Indirect free-kick",
    "Direct free-kick",
    "Corner",
    "Yellow card",
    "Red card",
    "Yellow->red card",
]
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASSES_V2)}


@dataclass(frozen=True)
class Event:
    """One labelled action in a match half."""

    half: int  # 1 or 2
    seconds: float  # time since the start of that half
    label: str
    class_idx: int
    visible: bool


def parse_game_time(game_time: str) -> tuple[int, int]:
    """Convert "1 - 13:10" into (half=1, seconds=790)."""
    half_str, clock = (part.strip() for part in game_time.split("-", 1))
    minutes, secs = clock.split(":")
    return int(half_str), int(minutes) * 60 + int(secs)


def parse_annotation(ann: dict) -> Event | None:
    """Turn one raw annotation dict into an Event, or None if its label is unknown."""
    label = ann["label"]
    if label not in CLASS_TO_IDX:
        return None
    half, clock_seconds = parse_game_time(ann["gameTime"])
    # Prefer millisecond "position" (more precise) and fall back to the gameTime clock.
    seconds = int(ann["position"]) / 1000 if "position" in ann else float(clock_seconds)
    return Event(
        half=half,
        seconds=seconds,
        label=label,
        class_idx=CLASS_TO_IDX[label],
        visible=ann.get("visibility", "visible") == "visible",
    )


def load_labels(path: str | Path) -> list[Event]:
    """Load all known-class events from a Labels-v2.json file, sorted by (half, time)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    events = [e for ann in data.get("annotations", []) if (e := parse_annotation(ann))]
    return sorted(events, key=lambda e: (e.half, e.seconds))
