"""CLI entry point for `python -m scripts.paper_v3`."""

import multiprocessing
import sys

from .pipeline import main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main(sys.argv[1:]))
