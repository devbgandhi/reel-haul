"""Download SoccerNet pre-extracted features + Labels-v2 (no NDA needed for these)."""

from __future__ import annotations

import argparse

from highlights.config import load_config


def download(soccernet_dir: str, feature_file: str, splits: list[str]) -> None:
    """Download features and labels for the given splits into ``soccernet_dir``."""
    from SoccerNet.Downloader import SoccerNetDownloader  # heavy import, only when needed

    downloader = SoccerNetDownloader(LocalDirectory=soccernet_dir)
    files = ["1_" + feature_file, "2_" + feature_file, "Labels-v2.json"]
    downloader.downloadGames(files=files, split=splits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/spotting.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    splits = cfg["splits"]["train"] + cfg["splits"]["valid"] + cfg["splits"]["test"]
    download(cfg["paths"]["soccernet_dir"], cfg["features"]["file_name"], splits)


if __name__ == "__main__":
    main()
