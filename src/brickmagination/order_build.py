"""Order lines from one of this project's own builds: an LDraw model file, or a finished run folder split into bags that
follow the building instructions. Nothing here uses the network or starts LPub3D.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from .booklet import resolve_run
from .engine import NONCE_PRELUDE, NONCE_VAR, new_marker, report_from, scrubbed_env
from .guard import check_file
from .order import Line
from .palette import write_palette

DEFAULT_BAG_PIECES = 150  # pieces per bag that the automatic bag count aims for
INHERIT = 16  # LDraw colour code: "the colour of the line that references this file"

_MARK = "BRICKMAGINATION_STEPS:"
_RUNNER = NONCE_PRELUDE + f"""
import json, runpy, sys
import brickagent
from brickmagination.instructions import order_steps
model = runpy.run_path(sys.argv[1], run_name="build_script")["build"]()
brickagent.check(model)
flat, steps = order_steps(model)
print("{_MARK}" + _NONCE + ":" + json.dumps([[[flat[i].stem, int(flat[i].color)] for i in s.parts] for s in steps]))
"""


# ---------------------------------------------------------------------------------------------------- model files
def _sections(text: str) -> dict[str, list[tuple[str, str]]]:
    """{sub-file name: [(colour, referenced name)]} of an MPD or LDR file; the first entry is the main model."""
    sections: dict[str, list[tuple[str, str]]] = {}
    current: list[tuple[str, str]] | None = None
    for line in text.splitlines():
        words = line.split(maxsplit=14)  # "1 colour x y z a b c d e f g h i name", and a name may hold spaces
        if words[:2] == ["0", "FILE"]:
            current = sections.setdefault(" ".join(words[2:]).lower(), [])
        elif words[:2] == ["0", "NOFILE"]:
            current = None
        elif len(words) == 15 and words[0] == "1":
            if current is None:
                if sections:  # outside every FILE block of an MPD
                    continue
                current = sections.setdefault("", [])  # a plain .ldr has no FILE line
            current.append((words[1], words[14].strip().lower()))
    return sections


def lines_from_model(path: str | Path) -> list[Line]:
    """Every placed part of an LDraw file (.mpd or .ldr), sub-models expanded, summed per part and colour."""
    sections = _sections(Path(path).read_text(encoding="utf-8-sig", errors="replace"))
    totals: Counter[tuple[str, int]] = Counter()

    def expand(name: str, inherited: int, seen: tuple[str, ...]) -> None:
        for code, ref in sections[name]:
            colour = int(code, 0)
            if colour == INHERIT:
                colour = inherited
            if ref in sections and not ref.endswith(".dat"):
                if ref in seen:
                    raise ValueError(f"{path}: sub-file {ref} includes itself")
                expand(ref, colour, (*seen, ref))
            elif not ref.endswith(".dat"):
                raise ValueError(f"{path}: sub-file {ref} is not in the file")
            elif colour == INHERIT:
                raise ValueError(f"{path}: part {ref} has colour {INHERIT} (inherit) with nothing to inherit from")
            else:
                totals[ref.removesuffix(".dat"), colour] += 1

    if sections:
        main = next(iter(sections))
        expand(main, INHERIT, (main,))
    if not totals:
        raise ValueError(f"{path}: no placed parts")
    return [Line(part, colour, qty) for (part, colour), qty in totals.items()]


# ---------------------------------------------------------------------------------------------------- bags
def bag_of_step(step_pieces: list[int], bags: int) -> list[int]:
    """The 1-based bag number of each instruction step, given the number of pieces in each step in order.

    Bags are runs of consecutive steps with about equal piece counts. With fewer steps than bags, each step is its own bag.
    """
    if bags < 1:
        raise ValueError(f"bags must be at least 1, not {bags}")
    out: list[int] = []
    bag, in_bag, left = 1, 0, sum(step_pieces)  # left: pieces not in a closed bag
    for i, pieces in enumerate(step_pieces):
        if i and bag < bags:
            target = left / (bags - bag + 1)
            # close the bag if the steps left are only enough for one each, or this step takes it further from its share
            if len(step_pieces) - i <= bags - bag or abs(in_bag + pieces - target) > abs(in_bag - target):
                bag, in_bag, left = bag + 1, 0, left - in_bag
        in_bag += pieces
        out.append(bag)
    return out


def auto_bags(pieces: int, bag_pieces: int = DEFAULT_BAG_PIECES) -> int:
    """How many bags a build of `pieces` pieces gets when nobody says."""
    if bag_pieces < 1:
        raise ValueError(f"bag pieces must be at least 1, not {bag_pieces}")
    if pieces < 0:
        raise ValueError(f"pieces cannot be negative, not {pieces}")
    if pieces * 3 <= bag_pieces * 4:  # up to a third over one bag's worth stays in one bag
        return 1
    return max(2, round(pieces / bag_pieces))


def bag_options(bags: str | None, bag_pieces: int | None) -> tuple[int | None, int]:
    """(bag count, or None for automatic; pieces per bag) from the --bags and --bag-pieces command options."""
    count = None
    if bags not in (None, "auto"):
        try:
            count = int(bags)
        except ValueError:
            count = 0
        if count < 1:
            raise ValueError(f"--bags must be a whole number of 1 or more, or auto, not {bags!r}")
    size = DEFAULT_BAG_PIECES if bag_pieces is None else bag_pieces
    if size < 1:
        raise ValueError(f"--bag-pieces must be at least 1, not {size}")
    return count, size


def describe_bags(bags: int, pieces: int, automatic: bool) -> str:
    """The line that tells the user how many bags were used."""
    text = f"{bags} bag{'s' if bags > 1 else ''}"
    if not automatic:
        return f"{text} (set with --bags)"
    return f"{text} (automatic, about {round(pieces / bags)} pieces each)" if bags > 1 else f"{text} (automatic)"


# ---------------------------------------------------------------------------------------------------- run folders
def _run_steps(run_dir: Path, timeout: float) -> list[list[tuple[str, int]]]:
    """(part, colour) of each instruction step of a run, in the order of the instructions PDF.

    As for the PDF, the model is rebuilt by running build.py (checked, scrubbed environment, isolated mode).
    This is a guard rail, not a sandbox (see SECURITY.md).
    """
    d = resolve_run(run_dir)
    problem = check_file(d / "build.py")  # model-written script: same static check as before any other run
    if problem:
        raise RuntimeError("build.py not run: " + problem)
    with tempfile.TemporaryDirectory() as tmp:
        palette = d / "palette.json"
        if not palette.exists():
            palette = Path(tmp) / "palette.json"  # the run folder is left as it is
            write_palette(palette)
        env = scrubbed_env()
        env["BRICKAGENT_SET"] = str(palette)
        nonce, marker = new_marker(_MARK)
        env[NONCE_VAR] = nonce
        try:
            p = subprocess.run([sys.executable, "-I", "-c", _RUNNER, str(d / "build.py")], cwd=d, env=env,
                               capture_output=True, text=True, errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"no usable model in {d}: build.py timed out after {timeout:g}s") from None
    steps, _ = report_from(p.stdout, marker, p.returncode)
    if not isinstance(steps, list):
        raise RuntimeError(f"no usable model in {d}: build.py failed:\n{p.stderr[-800:]}")
    return [[(part.lower(), colour) for part, colour in step] for step in steps]


def lines_from_run(run_dir: str | Path, bags: int | None = 1, *, bag_pieces: int = DEFAULT_BAG_PIECES,
                   timeout: float = 120, notes: list[str] | None = None) -> list[Line]:
    """Lines for a finished run folder. With more than one bag each line's group is "bag N", following the instruction steps.

    `bags` None means automatic (see auto_bags). One bag reads model.mpd; more bags need build.py, because the step order comes
    from the rebuilt model. build.py is not run when the automatic answer for model.mpd is one bag. When automatic wants more but
    the folder has no build.py, the model is one bag and a line saying so is added to `notes`.
    """
    if bags is not None and bags < 1:
        raise ValueError(f"bags must be at least 1, not {bags}")
    if bags is None or bags == 1:
        model = Path(run_dir) / "model.mpd"
        if not model.is_file():
            raise FileNotFoundError(f"no model.mpd in {run_dir}: is it a finished run folder?")
        lines = lines_from_model(model)
        if bags == 1 or auto_bags(sum(x.qty for x in lines), bag_pieces) == 1:
            return lines
    if not (Path(run_dir) / "build.py").exists():
        if bags is not None:
            raise FileNotFoundError(f"splitting into bags needs the folder's build.py, and there is none in {run_dir}; "
                                    "--bags 1 writes a single list")
        if notes is not None:
            notes.append("Written as 1 bag: the folder has no build script (build.py) to split it by instruction step.")
        return lines
    steps = _run_steps(Path(run_dir), timeout)
    if bags is None:  # count what the step list holds, as the instructions do
        bags = auto_bags(sum(map(len, steps)), bag_pieces)
    totals: Counter[tuple[int, str, int]] = Counter()
    for bag, step in zip(bag_of_step([len(s) for s in steps], bags), steps):
        for part, colour in step:
            totals[bag, part, colour] += 1
    if not totals:
        raise ValueError(f"no usable model in {run_dir}: it has no parts")
    return [Line(part, colour, qty, f"bag {bag}") for (bag, part, colour), qty in totals.items()]
