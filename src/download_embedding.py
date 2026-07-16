from __future__ import annotations

import os
import sys

from huggingface_hub import snapshot_download


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m src.download_embedding <model-name>")

    model_name = sys.argv[1]
    etag_timeout = float(os.getenv("EMBEDDING_ETAG_TIMEOUT_SECONDS", "10"))
    max_workers = int(os.getenv("EMBEDDING_DOWNLOAD_WORKERS", "4"))
    path = snapshot_download(
        repo_id=model_name,
        etag_timeout=etag_timeout,
        max_workers=max_workers,
    )
    print(path)


if __name__ == "__main__":
    main()
