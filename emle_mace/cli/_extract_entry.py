"""CLI entry point wrapper for emle-mace-extract-symmetrix (see _eval_entry.py)."""

import os

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def main():
    # Deferred import: the env var must be set before e3nn is imported.
    from emle_mace.tools.extract_symmetrix import main as _main
    _main()
