"""Built-in "basic" palette: plain geometric parts in common colours, in BRICKAGENT_SET format.

The family and colour definitions live in config/basic_palette.toml. The same definitions are
meant to act as filters when a palette is later built from real set inventories.
"""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "basic_palette.toml"


def load_config(path: str | Path | None = None) -> dict:
    """Parse the palette config: {'colours': [...], 'families': {name: {'parts': [[stem, name], ...]}}}."""
    with open(path or DEFAULT_CONFIG, "rb") as f:
        return tomllib.load(f)


def build_palette(
    stock: int | None = None,
    colours: list[str] | None = None,
    families: list[str] | None = None,
    config: dict | None = None,
) -> dict[str, dict[str, int | None]]:
    """{part stem: {colour name: max count or None}}. stock caps every part/colour pair; None is unlimited."""
    config = config or load_config()
    if stock is not None and stock < 1:
        raise ValueError("stock must be a positive integer or None")
    chosen = list(config["colours"] if colours is None else colours)
    known = config["families"]
    wanted = list(known if families is None else families)
    if unknown := [f for f in wanted if f not in known]:
        raise KeyError(f"unknown families {unknown}; choose from {list(known)}")
    if colours is not None:  # Fail early on a name the engine would not accept.
        from brickagent import color

        for c in chosen:
            color(c)
    return {stem: {c: stock for c in chosen} for f in wanted for stem, _ in known[f]["parts"]}


def write_palette(path: str | Path, **kwargs) -> Path:
    """Write a palette as JSON for the BRICKAGENT_SET environment variable."""
    path = Path(path)
    path.write_text(json.dumps(build_palette(**kwargs), indent=1))
    return path


def _height(stem: str) -> int:
    """Body height in plates (studs excluded), from the engine's bounds."""
    from brickagent import measure

    lo, hi = measure(stem)
    top = 0 if lo[1] == -4 else lo[1]  # A -4 LDU top is the stud, not the body.
    return round((hi[1] - top) / 8)


def summary(palette: dict, config: dict | None = None) -> str:
    """Compact text for a model prompt: families, parts with footprint (studs) and height (plates), colours, stock."""
    config = config or load_config()
    names = {stem: name for f in config["families"].values() for stem, name in f["parts"]}
    colours = sorted({c for v in palette.values() for c in v})
    counts = {n for v in palette.values() for n in v.values()}
    stock = "unlimited of each part and colour" if counts <= {None} else f"at most {max(n for n in counts if n)} of each part per colour"
    lines = [
        "Parts (LDraw number, name with stud footprint, h = height in plates; a brick is h3; studs not counted):"
    ]
    for fam, spec in config["families"].items():
        items = [f"{s} {n} h{_height(s)}" for s, n in spec["parts"] if s in palette]
        if items:
            lines.append(f"{fam}: " + "; ".join(items))
    lines.append("Colours: " + ", ".join(colours))
    lines.append(f"Stock: {stock}; {len(palette)} parts.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Write the basic palette in BRICKAGENT_SET format.")
    ap.add_argument("--out", default="palette.json")
    ap.add_argument("--stock", type=int, default=None, help="cap every part/colour at N (default unlimited)")
    ap.add_argument("--colours", default=None, help="comma-separated colour names (default: config list)")
    ap.add_argument("--families", default=None, help="comma-separated family names (default: all)")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    config = load_config(a.config)
    palette = build_palette(
        a.stock,
        a.colours.split(",") if a.colours else None,
        a.families.split(",") if a.families else None,
        config,
    )
    Path(a.out).write_text(json.dumps(palette, indent=1))
    print(summary(palette, config))


if __name__ == "__main__":
    main()
