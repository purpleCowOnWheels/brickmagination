"""Order writer: turn a list of parts into upload-ready part lists for Brickwith (brickwith.com, the Gobricks shop).

One Rebrickable-format CSV is written per group, plus order_summary.csv. Brickwith packs each uploaded part list as its own
bag, so one file per group is how the parts arrive already separated. Only `--set` uses the network
(see order_set.py).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .inventory import KEY_VAR, NOT_REAL_COLOURS, InventoryError, _norm_colour, colour_tables
from .palette import load_config

DEFAULT_OUT = Path("orders") / "order"
DEFAULT_GROUP = "order"
BY_CHOICES = ("group", "all", "part", "part-colour")
SUMMARY_NAME = "order_summary.csv"
LIST_RE = re.compile(r"(\d{2}|[1-9]\d{2})_[a-z0-9_]*\.csv")  # NN_<slug>.csv, the names write_order gives list files

# This repo's LDraw number -> Rebrickable part ID, only where they differ. Both are verified against Brickwith's own product
# data. Every other part passes through unchanged; Brickwith's upload page reports anything it cannot match.
REBRICKABLE_PARTS = {"3023b": "3023", "3665a": "3665"}

# LDraw colour code -> Rebrickable colour ID, only where they differ. Verified against Brickwith's own colour table: these are
# the only differences among the 63 colours Brickwith sells. Every other colour passes through unchanged. Apply once, never
# chained (330 -> 326 and 326 -> 158 overlap).
REBRICKABLE_COLOURS = {353: 1050, 330: 326, 326: 158, 37: 45, 57: 182, 43: 41}


@dataclass(frozen=True)
class Line:
    part: str       # LDraw part number as used in this repo's palette, e.g. "3001", "3023b"
    colour: int     # LDraw colour code, e.g. 4 for red
    qty: int        # > 0
    group: str = "" # optional group / bag name
    rb_colour: int | None = None  # Rebrickable colour ID when the source knows it; overrides the LDraw-to-Rebrickable lookup


@dataclass
class OrderResult:
    out_dir: Path
    files: list[Path]  # the list files, in group order
    summary: Path
    groups: int        # number of list files
    lines: int         # rows across all list files
    pieces: int        # sum of quantities


# ---------------------------------------------------------------------------------------------------- input
def _colour_code(cell: str) -> int | None:
    """LDraw code for a cell holding a code or a colour name; None if the repo does not know it."""
    by_name, _ = colour_tables()
    try:
        code = int(cell)
    except ValueError:
        code = by_name.get(_norm_colour(cell))
    return code if code is not None and code not in NOT_REAL_COLOURS and code in by_name.values() else None


def read_parts_csv(path: str | Path) -> list[Line]:
    """Lines from a CSV with a header row: part, colour|color, quantity|qty and optionally group|bag (any case)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        rows = ((reader.line_num, [c.strip() for c in row]) for row in reader)
        rows = ((n, row) for n, row in rows if any(row))  # blank lines are skipped
        header_at, header = next(rows, (1, []))
        names = [h.lower() for h in header]

        def column(*aliases: str, required: bool = True) -> int | None:
            for a in aliases:
                if a in names:
                    return names.index(a)
            if required:
                raise ValueError(f"{path}, line {header_at}: missing column {' or '.join(aliases)} in the header row")
            return None

        at = {"part": column("part"), "colour": column("colour", "color"), "quantity": column("quantity", "qty")}
        group_at = column("group", "bag", required=False)
        lines = []
        for n, row in rows:
            def cell(i: int | None) -> str:
                return row[i] if i is not None and i < len(row) else ""

            values = {k: cell(i) for k, i in at.items()}
            if empty := [k for k, v in values.items() if not v]:
                raise ValueError(f"{path}, line {n}: missing {', '.join(empty)}")
            code = _colour_code(values["colour"])
            if code is None:
                raise ValueError(f"{path}, line {n}: unknown colour {values['colour']!r}")
            try:
                qty = int(values["quantity"])
            except ValueError:
                qty = 0
            if qty <= 0:
                raise ValueError(f"{path}, line {n}: quantity must be a positive whole number, not {values['quantity']!r}")
            lines.append(Line(values["part"].lower(), code, qty, cell(group_at)))
    return lines


# ---------------------------------------------------------------------------------------------------- grouping
def rebrickable_part(part: str) -> str:
    """The Rebrickable part ID written to the upload file."""
    return REBRICKABLE_PARTS.get(part, part)


def _part_name(part: str) -> str:
    families = load_config()["families"].values()
    return next((name for f in families for stem, name in f["parts"] if stem == part), part)


def _colour_name(code: int) -> str:
    return colour_tables()[1].get(code, str(code))


def group_lines(lines: list[Line], by: str = "group") -> dict[str, list[Line]]:
    """{group name: lines}, groups in order of first appearance, equal (part, colour, rb_colour) lines in a group added
    together.

    Each returned line carries the name of the group it is in.
    """
    if by not in BY_CHOICES:
        raise ValueError(f"unknown grouping {by!r}; use one of: {', '.join(BY_CHOICES)}")
    totals: dict[str, dict[tuple[str, int, int | None], int]] = {}
    for line in lines:
        if by == "group":
            name = line.group or DEFAULT_GROUP
        elif by == "all":
            name = DEFAULT_GROUP
        elif by == "part":
            name = _part_name(line.part)
        else:
            name = f"{_part_name(line.part)} {_colour_name(line.colour)}"
        group = totals.setdefault(name, {})
        key = line.part, line.colour, line.rb_colour
        group[key] = group.get(key, 0) + line.qty
    return {name: [Line(p, c, q, name, rb) for (p, c, rb), q in group.items()] for name, group in totals.items()}


# ---------------------------------------------------------------------------------------------------- output
def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "group"


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def write_order(lines: list[Line], out_dir: str | Path, by: str = "group") -> OrderResult:
    """Write one NN_<slug>.csv per group and order_summary.csv, replacing those of an earlier order in out_dir."""
    groups = group_lines(lines, by)
    if not groups:
        raise ValueError("no parts to order: the list is empty")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():  # stale lists must not linger; anything else is left alone
        if old.is_file() and (old.name == SUMMARY_NAME or LIST_RE.fullmatch(old.name)):
            old.unlink()

    files, summary_rows, list_lines, pieces = [], [], 0, 0
    for n, (name, group) in enumerate(groups.items(), 1):
        totals: dict[tuple[str, int], int] = {}  # by LDraw colour, for the summary
        listed: dict[tuple[str, int], int] = {}  # by the colour ID written to the list
        for line in group:  # two LDraw numbers can be one Rebrickable part
            part = rebrickable_part(line.part)
            colour_id = line.rb_colour if line.rb_colour is not None else REBRICKABLE_COLOURS.get(line.colour, line.colour)
            totals[part, line.colour] = totals.get((part, line.colour), 0) + line.qty
            listed[part, colour_id] = listed.get((part, colour_id), 0) + line.qty
        rows = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
        list_rows = sorted(listed.items(), key=lambda kv: (-kv[1], kv[0]))
        path = out / f"{n:02d}_{_slug(name)}.csv"
        _write_csv(path, ["Part", "Color", "Quantity"], [[part, colour_id, qty] for (part, colour_id), qty in list_rows])
        files.append(path)
        summary_rows += [[path.name, name, part, _colour_name(colour), colour, qty] for (part, colour), qty in rows]
        list_lines += len(list_rows)
        pieces += sum(totals.values())
    summary = out / SUMMARY_NAME
    _write_csv(summary, ["list_file", "group", "part", "colour", "colour_code", "quantity"], summary_rows)
    return OrderResult(out, files, summary, len(files), list_lines, pieces)


# ---------------------------------------------------------------------------------------------------- command
def add_arguments(ap: argparse.ArgumentParser) -> None:
    from .order_build import DEFAULT_BAG_PIECES  # here: order_build imports this module

    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--parts", metavar="FILE",
                     help="CSV with a header row: part, colour (LDraw code or name), quantity and optionally group")
    src.add_argument("--run", metavar="DIR", help="a finished run folder")
    src.add_argument("--model", metavar="FILE", help="an LDraw model file (.mpd or .ldr)")
    src.add_argument("--set", metavar="NUM", help=f"set number, e.g. 31108-1 (needs {KEY_VAR} unless the set is cached)")
    ap.add_argument("--bags", metavar="N",
                    help="with --run: split into N bags that follow the building instructions, or auto to choose by the size of "
                         "the build (default: auto)")
    ap.add_argument("--bag-pieces", type=int, metavar="N",
                    help=f"with --run: pieces per bag that auto aims for (default: {DEFAULT_BAG_PIECES})")
    ap.add_argument("--refresh", action="store_true", help="with --set: fetch again even if a cached copy exists")
    ap.add_argument("--out", default=str(DEFAULT_OUT), metavar="DIR", help="folder for the part lists (default: %(default)s)")
    ap.add_argument("--by", choices=BY_CHOICES, default="group", help="how to split the lists (default: %(default)s)")


def run_order(a: argparse.Namespace) -> int:
    from .order_build import bag_options, describe_bags, lines_from_model, lines_from_run  # here: order_build imports this module

    given = "--bags" if a.bags is not None else "--bag-pieces" if a.bag_pieces is not None else None
    if given and not a.run:
        print(f"brickmagination order: {given} only works with --run", file=sys.stderr)
        return 1
    notes: list[str] = []
    try:
        lines: list[Line] = []
        if a.parts:
            lines = read_parts_csv(a.parts)
        elif a.run:
            bags, bag_pieces = bag_options(a.bags, a.bag_pieces)
            automatic = bags is None
            if automatic and a.by != "group":  # these lists ignore bags, so there is no reason to run build.py
                lines = lines_from_run(a.run)
            else:
                lines = lines_from_run(a.run, bags, bag_pieces=bag_pieces, notes=notes)
                if not notes:  # a note already says how many bags and why
                    used = len({x.group for x in lines})  # fewer than asked if the steps run out
                    notes.append(describe_bags(used, sum(x.qty for x in lines), automatic))
        elif a.model:
            lines = lines_from_model(a.model)
        elif a.set:
            from .order_set import lines_from_set, set_notes  # imported here: order_set imports this module
            from .providers import load_var

            skipped = []
            lines = lines_from_set(a.set, key=load_var(KEY_VAR), refresh=a.refresh, skipped=skipped)
            notes = set_notes(skipped)
            if skipped and not lines:
                raise ValueError(f"no parts to order: every part of the set was skipped. {notes[-1]}")
        res = write_order(lines, a.out, a.by)
    except (OSError, RuntimeError, ValueError, csv.Error, InventoryError) as e:
        print(f"brickmagination order: {e}", file=sys.stderr)
        return 1
    print(f"Wrote {res.groups} part list(s), {res.lines} line(s), {res.pieces} piece(s) to {res.out_dir}")
    print("Upload each list at Brickwith's part-list upload page as its own part list, so each is packed as a separate bag.")
    for note in notes:
        print(note)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="brickmagination order",
                                 description="Write Brickwith part lists from a parts list, one of this project's "
                                             "builds, a model file or a set number.")
    add_arguments(ap)
    return run_order(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
