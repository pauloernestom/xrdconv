"""Command line interface: ``xrdconv``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .api import _axis, convert_many, list_formats, read, write
from .background import remove_background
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


def _background_options(args) -> Optional[dict]:
    """The --bg* choices as remove_background() arguments (None: keep the background)."""
    if args.bg_points and args.bg:
        raise ValueError("give either --bg or --bg-points, not both")
    if args.bg_points:
        try:
            points = [float(v) for v in args.bg_points.replace(";", ",").split(",") if v.strip()]
        except ValueError:
            raise ValueError(f"--bg-points takes numbers separated by commas, not {args.bg_points!r}")
        if not points:
            raise ValueError("--bg-points is empty")
        if args.bg_width is not None:
            raise ValueError("--bg-width goes with --bg snip")
        return {"points": points, "order": 3 if args.bg_order is None else args.bg_order}
    if args.bg:
        method = "snip" if args.bg == "auto" else args.bg
        bg: dict = {"method": method}
        if args.bg_order is not None:
            if method == "snip":
                raise ValueError("--bg-order goes with --bg poly or --bg-points")
            bg["order"] = args.bg_order
        if args.bg_width is not None:
            if method != "snip":
                raise ValueError("--bg-width goes with --bg snip")
            bg["width"] = args.bg_width
        return bg
    if args.bg_order is not None or args.bg_width is not None or args.bg_save:
        raise ValueError("--bg-order, --bg-width and --bg-save need --bg or --bg-points")
    return None


def _save_background(src, dest: Path, args, background: dict, axis: dict) -> Path:
    """Write the background curve of ``src`` next to ``dest`` as <stem>_bg<ext>."""
    _net, bg = remove_background(read(src, format=args.from_format), **background)
    if axis:
        bg = _axis(bg, "q", axis.get("wavelength"), axis.get("energy"))
    target = dest.with_name(dest.stem + "_bg" + dest.suffix)
    if target.exists() and not args.force and target.resolve() != dest.resolve():
        raise FileExistsError(f"{target} exists (pass --force)")
    write(bg, target, format=args.to)
    return target


def _cmd_convert(args) -> int:
    background = _background_options(args)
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
        if background:
            p = remove_background(p, **background)[0]
        if args.q:
            p = p.to_q(args.wavelength, energy=args.energy)
        write(p, args.output, format=args.to, **options)
        print(f"{args.files[0]} -> {args.output}")
        if args.bg_save:
            print(f"background -> {_save_background(args.files[0], out, args, background, axis)}")
        return 0
    if not args.to:
        print("error: --to is required when converting several files", file=sys.stderr)
        return 2
    rc = 0
    for f in args.files:
        try:
            out = convert_many([f], args.to, args.output, from_format=args.from_format,
                               overwrite=args.force, background=background, **axis, **options)
            print(f"{f} -> {out[0]}")
            if args.bg_save:
                print(f"background -> {_save_background(f, out[0], args, background, axis)}")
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
    bg = pc.add_argument_group("background removal")
    bg.add_argument("--bg", choices=["auto", "snip", "poly"],
                    help="subtract an automatic background: snip (= auto, peak clipping) or "
                         "poly (iterative polynomial fit)")
    bg.add_argument("--bg-points", metavar="X,X,...",
                    help="subtract a polynomial through these 2-theta positions between the peaks "
                         "(each takes the local intensity)")
    bg.add_argument("--bg-order", type=int, metavar="N",
                    help="polynomial order for --bg-points (default 3) or --bg poly (default 4)")
    bg.add_argument("--bg-width", type=float, metavar="W",
                    help="--bg snip: widest feature treated as a peak, in degrees 2-theta "
                         "(default: 1/30 of the scan range)")
    bg.add_argument("--bg-save", action="store_true",
                    help="also write the background curve as <name>_bg.<ext>")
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
