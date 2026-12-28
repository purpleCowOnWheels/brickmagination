"""The parts of one official set, as order lines, from Rebrickable.

Unlike `inventory`, nothing is reduced to the basic palette: an order needs every part of the set, with the Rebrickable part
number as given. The download, its cache and the API key rules are inventory.py's.
"""

from __future__ import annotations

from pathlib import Path

from .inventory import DEFAULT_DIR, NOT_REAL_COLOURS, Row, fetch_set_parts, rows_from_api
from .order import Line


def lines_from_set(set_num: str, *, key: str = "", cache_dir: str | Path = DEFAULT_DIR / "cache", refresh: bool = False,
                   skipped: list[Row] | None = None) -> list[Line]:
    """The set's parts without spares, one Line per part and colour, carrying Rebrickable's own colour ID.

    A part whose colour has no LDraw code cannot be a Line: its Row is appended to `skipped`.
    """
    results, _ = fetch_set_parts(set_num, key=key, cache_dir=cache_dir, refresh=refresh)
    totals: dict[tuple[str, int, int | None], int] = {}
    for result in results:
        rows, _ = rows_from_api([result])  # one at a time: a Row does not keep Rebrickable's colour ID
        if not rows:  # a spare
            continue
        row = rows[0]
        if row.ldraw_colour is None or row.ldraw_colour in NOT_REAL_COLOURS:
            if skipped is not None:
                skipped.append(row)
            continue
        k = row.part_num.lower(), row.ldraw_colour, result["color"].get("id")
        totals[k] = totals.get(k, 0) + row.quantity
    return [Line(part, colour, qty, rb_colour=rb) for (part, colour, rb), qty in totals.items()]


def set_notes(skipped: list[Row]) -> list[str]:
    """What the user should know about an order made from a set."""
    notes = ["Spare parts in the set were left out.",
             "Minifigures are not part of a set's parts list here and are not ordered.",
             "Printed parts and stickers may not be available at Brickwith; its upload page will list anything it cannot match."]
    if skipped:
        which = "; ".join(f"{r.part_num} {r.colour} x{r.quantity}" for r in skipped)
        notes.append(f"NOT ordered, because the colour has no LDraw colour code: {len(skipped)} part(s), "
                     f"{sum(r.quantity for r in skipped)} piece(s): {which}")
    return notes
