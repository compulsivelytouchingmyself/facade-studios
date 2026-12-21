"""Rebuild one project's approved timeline from the command line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import assemble_feature  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project_id")
    args = parser.parse_args()
    project = assemble_feature(args.project_id)
    print(project.assembled_video_url)


if __name__ == "__main__":
    main()

