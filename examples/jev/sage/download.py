"""Fetch the pinned Sage text shards from the public Hugging Face repository."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="0", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    from huggingface_hub import snapshot_download

    from areno.experimental.sage import FILES, MODEL, REVISION

    snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES, local_dir=args.output, max_workers=4, token=False)
    if not all((args.output / name).is_file() for name in FILES):
        raise FileNotFoundError("Incomplete Sage text snapshot")


if __name__ == "__main__":
    main()
