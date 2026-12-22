"""Command line interface of the `subtitler` command."""

import argparse
import sys

from . import __version__
from .config import KEYS, ConfigError, config_path, interactive_setup, load_config, save_config
from .config import set_value as set_config_value

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130


def cmd_config(args: argparse.Namespace) -> int:
    """Show, set or interactively configure the settings.

    Args:
        args: Parsed arguments of the `config` subcommand.

    Returns:
        Exit code.
    """
    config = load_config()
    if args.show:
        print(f"# {config_path()}")
        for key in KEYS:
            value = getattr(config, key)
            print(f"{key} = {value if value is not None else '(not set)'}")
    elif args.key is not None and args.value is None:
        if args.key not in KEYS:
            raise ConfigError(f"unknown setting '{args.key}'; valid settings: {', '.join(KEYS)}")
        value = getattr(config, args.key)
        print(value if value is not None else "")
    elif args.key is not None:
        set_config_value(config, args.key, args.value)
        save_config(config)
    else:
        interactive_setup(config)
    return EXIT_OK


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
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    config = commands.add_parser(
        "config",
        help="show or change the settings",
        description="Without arguments: interactive setup. "
        "With KEY: print one setting. With KEY VALUE: set it (empty VALUE resets it).",
    )
    config.add_argument("key", nargs="?", metavar="KEY", help=f"one of: {', '.join(KEYS)}")
    config.add_argument("value", nargs="?", metavar="VALUE")
    config.add_argument("--show", action="store_true", help="print all settings")
    config.set_defaults(handler=cmd_config)
    return parser


def main() -> None:
    """Entry point of the `subtitler` console script."""
    args = build_parser().parse_args()
    try:
        code = args.handler(args)
    except (ConfigError, OSError) as error:
        print(f"subtitler: error: {error}", file=sys.stderr)
        code = EXIT_FAILED
    except (KeyboardInterrupt, EOFError):
        print("\naborted", file=sys.stderr)
        code = EXIT_INTERRUPTED
    sys.exit(code)
