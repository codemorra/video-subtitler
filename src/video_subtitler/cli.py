"""Command line interface of the `subtitler` command."""

import argparse

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with all subcommands.

    Returns:
        The configured top-level parser.
    """
    parser = argparse.ArgumentParser(
        prog="subtitler",
        description="Transcribe, translate and embed video subtitles locally.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main() -> None:
    """Entry point of the `subtitler` console script."""
    build_parser().parse_args()
