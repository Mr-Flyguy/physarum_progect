"""Run the lunar rover route experiments from the repository root."""

import multiprocessing

from lunar.cli import Experiment, cli, closure_surface, library_versions, select_closure, write_network


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(cli())
