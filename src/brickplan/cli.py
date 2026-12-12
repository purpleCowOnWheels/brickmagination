"""brickplan command line: build and compare."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from .agent import run_build, slugify


def _row(r: dict) -> str:
    c = r.get("est_cost_usd")
    return (f"| {r['model']} | {'yes' if r['valid'] else 'no'} | {r['parts']} | {r['turns']} | {r['input_tokens']:,} | "
            f"{r['output_tokens']:,} | {'$%.2f' % c if c is not None else '-'} | {r['seconds']:.0f} | {r['stop_reason']}"
            f"{' (' + ' '.join(r['error'].split())[:70].replace('|', '/') + ')' if r.get('error') else ''} |")


def write_comparison(folder: Path, prompt: str, results: list[dict]) -> None:
    lines = [f"# Comparison: {prompt}", "", "| model | valid | parts | turns | tokens in | tokens out | est. cost | seconds | stop reason |",
             "|---|---|---|---|---|---|---|---|---|", *map(_row, results), ""]
    try:
        from PIL import Image, ImageDraw

        shots = [(r["model"], folder / r["_dir"] / "final_home.png") for r in results]
        shots = [(m, p) for m, p in shots if p.exists()]
        if shots:
            ims = []
            for m, p in shots:
                im = Image.open(p).convert("RGB")
                im.thumbnail((600, 600))
                ImageDraw.Draw(im).text((8, 6), m, fill=(0, 0, 0))
                ims.append(im)
            sheet = Image.new("RGB", (600 * len(ims), 600), "white")
            for i, im in enumerate(ims):
                sheet.paste(im, (600 * i, 0))
            sheet.save(folder / "contact_sheet.png")
            lines.append("![final home renders](contact_sheet.png)")
    except ImportError:
        lines.append("(Pillow not installed: no contact sheet)")
    (folder / "comparison.md").write_text("\n".join(lines) + "\n")


def add_instructions(r: dict, out: Path) -> dict:
    """After a valid build, make the PDF in the run folder and record it in result.json."""
    from .booklet import make_booklet

    d = Path(r["run_dir"])
    if not r["valid"]:
        r["instructions_error"] = "build is not valid, no instructions made"
    else:
        try:
            t = time.time()
            info = make_booklet(d)
            r["instructions"] = {"pdf": info["pdf"], "pages": info["pages"], "steps": info["steps"],
                                 "seconds": round(time.time() - t, 1)}
        except Exception as e:  # keep the build result even if the booklet fails
            r["instructions_error"] = str(e)[:1500]
    (d / "result.json").write_text(json.dumps(r, indent=1, default=str))
    return r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="brickplan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "run", "compare"):
        p = sub.add_parser(name)
        p.add_argument("prompt_pos", nargs="?", default="", metavar="PROMPT")
        p.add_argument("--prompt", default="")
        p.add_argument("--image")
        p.add_argument("--max-parts", type=int, default=60)
        p.add_argument("--stock", type=int, default=None, help="cap every part/colour at N")
        p.add_argument("--out", default="runs")
        p.add_argument("--max-turns", type=int, default=25)
        p.add_argument("--max-output-tokens", type=int, default=250_000, help="total per run, thinking included")
        p.add_argument("--wall-clock", type=float, default=1800, help="seconds per run")
        p.add_argument("--max-cost", type=float, default=3.0, help="USD per model run (estimate, Gemini 4 input at 1.25x)")
        p.add_argument("--max-total-tokens", type=int, default=1_000_000,
                       help="token cap per run, used instead of --max-cost for models with no known price")
        p.add_argument("--max-renders", "--max-views", dest="max_renders", type=int, default=20, help="view() render calls per run")
        if name in ("build", "run"):
            p.add_argument("--model", default="gemini-4-neon")
        else:
            p.add_argument("--models", required=True, help="comma-separated")
    ip = sub.add_parser("instructions", help="make the instructions PDF from an existing run folder (no model call)")
    ip.add_argument("path", help="run folder, or its build.py / model.mpd")
    ip.add_argument("--title")
    ip.add_argument("--image", help="reference image for the cover (default: the run's reference.*)")
    a = ap.parse_args(argv)
    if a.cmd == "instructions":
        from .booklet import make_booklet

        info = make_booklet(a.path, a.title, a.image)
        print(json.dumps(info, indent=1))
        return 0
    a.prompt = a.prompt or a.prompt_pos
    if not (a.prompt or a.image):
        ap.error("give --prompt and/or --image")
    kw = dict(image=a.image, max_parts=a.max_parts, stock=a.stock, max_turns=a.max_turns,
              max_output_tokens=a.max_output_tokens, wall_clock=a.wall_clock,
              max_cost=a.max_cost, max_total_tokens=a.max_total_tokens, max_renders=a.max_renders)
    if a.cmd in ("build", "run"):
        r = run_build(a.prompt, a.model, out=a.out, **kw)
        if a.cmd == "run":
            r = add_instructions(r, Path(a.out))
        print(json.dumps(r, indent=1, default=str))
        return 0 if r["valid"] else 1
    folder = Path(a.out) / f"{datetime.now():%Y%m%d-%H%M%S}-compare-{slugify(a.prompt or 'image')}"
    results = []
    for model in a.models.split(","):
        d = folder / model
        r = run_build(a.prompt, model, run_dir=d, **kw)
        r["_dir"] = model
        results.append(r)
        print(_row(r), file=sys.stderr)
    write_comparison(folder, a.prompt, results)
    print(folder / "comparison.md")
    return 0
