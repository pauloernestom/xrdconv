"""Command line interface: ``xrdconv``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .api import convert_many, list_formats, read, write
from .base import FormatError


def _cmd_formats(_args) -> int:
    print(f"{'name':<13} {'R':1} {'W':1}  {'extensions':<22} description")
    for f in list_formats():
        print(f"{f['name']:<13} {'x' if f['read'] else '-'} {'x' if f['write'] else '-'}  "
              f"{' '.join(f['extensions']):<22} {f['description']}")
    return 0


def _cmd_info(args) -> int:
    rc = 0
    for path in args.files:
        try:
            p = read(path, format=args.from_format)
        except (FormatError, OSError, ValueError) as e:
            print(f"{path}: error: {e}", file=sys.stderr)
            rc = 1
            continue
        print(f"== {path}")
        print(p.summary())
    return rc


def _cmd_convert(args) -> int:
    options = {}
    if args.scan is not None:
        options["scan"] = args.scan
    if args.header:
        options["header"] = True
    axis = {}
    if args.q:
        axis = {"x_axis": "q", "wavelength": args.wavelength, "energy": args.energy}
    elif args.wavelength is not None or args.energy is not None:
        print("error: --wavelength and --energy go with --q", file=sys.stderr)
        return 2
    out = Path(args.output) if args.output else None
    if out and len(args.files) == 1 and not out.is_dir() and out.suffix:
        p = read(args.files[0], format=args.from_format)
        if args.q:
            p = p.to_q(args.wavelength, energy=args.energy)
        write(p, args.output, format=args.to, **options)
        print(f"{args.files[0]} -> {args.output}")
        return 0
    if not args.to:
        print("error: --to is required when converting several files", file=sys.stderr)
        return 2
    rc = 0
    for f in args.files:
        try:
            out = convert_many([f], args.to, args.output, from_format=args.from_format,
                               overwrite=args.force, **axis, **options)
            print(f"{f} -> {out[0]}")
        except (FormatError, OSError, ValueError, KeyError) as e:
            print(f"{f}: error: {e}", file=sys.stderr)
            rc = 1
    return rc


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="xrdconv", description="Convert X-ray powder diffraction files.")
    ap.add_argument("--version", action="version", version=f"xrdconv {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("formats", help="list supported formats").set_defaults(func=_cmd_formats)

    pi = sub.add_parser("info", help="show what a file contains")
    pi.add_argument("files", nargs="+")
    pi.add_argument("--from", dest="from_format", help="input format (default: detect)")
    pi.set_defaults(func=_cmd_info)

    pc = sub.add_parser("convert", help="convert files")
    pc.add_argument("files", nargs="+")
    pc.add_argument("-t", "--to", help="output format name (see 'xrdconv formats')")
    pc.add_argument("-o", "--output", help="output file (one input) or folder")
    pc.add_argument("--from", dest="from_format", help="input format (default: detect)")
    pc.add_argument("--scan", type=int, help="scan index for single-scan formats (-1 merges)")
    pc.add_argument("--header", action="store_true", help="write comment header (XY formats)")
    pc.add_argument("--q", action="store_true",
                    help="write Q = 4 pi sin(theta)/lambda (1/A) instead of 2-theta; "
                         "uses the file's wavelength unless --wavelength or --energy is given")
    wl = pc.add_mutually_exclusive_group()
    wl.add_argument("--wavelength", type=float, metavar="A", help="X-ray wavelength in angstrom, for --q")
    wl.add_argument("--energy", type=float, metavar="KEV", help="X-ray energy in keV, for --q (lambda = 12.398 / E)")
    pc.add_argument("-f", "--force", action="store_true", help="overwrite existing files")
    pc.set_defaults(func=_cmd_convert)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except (FormatError, KeyError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
