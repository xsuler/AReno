"""Fetch one pinned Strands v2 snapshot directly from ModelScope."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Affects only this download process. Apply before importing the hub client.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(name, None)
        os.environ.pop(name.lower(), None)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    os.environ.setdefault("MODELSCOPE_DOWNLOAD_PARALLEL_WORKERS", "10")
    os.environ.setdefault("MODELSCOPE_DOWNLOAD_PART_SIZE_MB", "32")
    from modelscope import snapshot_download

    from areno.experimental.strands import MODEL, REVISION

    snapshot_download(MODEL, revision=REVISION, local_dir=str(args.output), max_workers=2)


if __name__ == "__main__":
    main()
