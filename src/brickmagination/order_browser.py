"""Put an order's part lists in the Brickwith shopping bag, in a browser window you can watch (the `order-fill` command).

Each list file from the `order` command is uploaded to Brickwith's part-list upload page and added to the bag as its own part
list. It then stops on the bag page. This uploads your part lists to brickwith.com. It needs Playwright (optional, imported only
when a browser is started) and Chromium, and it can break whenever Brickwith changes its site.

Safety: the only buttons this module clicks are the two "Add to Bag" buttons (on the upload page and in the dialog it opens).
The only things it fills in are the file input and, for more than one copy, the copies count. It does not check out, sign in,
accept cookies, or enter any address or payment detail: a person finishes the order by hand.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .order import DEFAULT_OUT, LIST_RE

UPLOAD_URL = "https://www.brickwith.com/en/part-list/upload"
BAG_URL = "https://www.brickwith.com/en/cart"
ADD_TO_BAG = 'button:has-text("Add to Bag")'
FILE_INPUT = "input[type=file]"
COPIES_INPUT = "input[type=number], input[inputmode=numeric]"
COPIES_QUESTION = "How many copies?"
TIMEOUT = 30.0  # seconds, for each wait
INSTALL_HINT = ("Playwright is not installed: in the repository run `uv sync --extra order-fill` and then "
                "`uv run playwright install chromium` (with the skill script, use `uv run --with playwright`).")


class PlaywrightMissing(RuntimeError):
    pass


@dataclass
class ListResult:
    name: str
    ok: bool = False
    pieces: int | None = None
    subtotal: float | None = None
    available: int | None = None
    not_available: int | None = None
    error: str | None = None  # names the step that failed


@dataclass
class FillResult:
    lists: list[ListResult] = field(default_factory=list)
    bag_items: int | None = None
    bag_subtotal: float | None = None
    bag_error: str | None = None

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.lists) and self.bag_error is None


# ---------------------------------------------------------------------------------------------------- input and page text
def list_files(order_dir: str | Path) -> list[Path]:
    """The list files of an order folder, in number order. The summary file is not one of them."""
    d = Path(order_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"no order folder at {d}; make one with the `order` command")
    files = [p for p in d.iterdir() if p.is_file() and LIST_RE.fullmatch(p.name)]
    if not files:
        raise ValueError(f"no part lists (NN_<name>.csv) in {d}; make them with the `order` command")
    return sorted(files, key=lambda p: (int(p.name.split("_")[0]), p.name))


def _number(pattern: str, text: str, kind: type = int):
    m = re.search(pattern, text)
    return kind(m.group(1).replace(",", "")) if m else None


def parse_match(text: str) -> dict:
    """What the upload page says it matched; anything not found is None."""
    return {"available": _number(r"Available for Purchase \((\d+)\)", text),
            "not_available": _number(r"Not Available \((\d+)\)", text),
            "items": _number(r"([\d,]+) items?, [\d,]+ total pieces", text),
            "pieces": _number(r"[\d,]+ items?, ([\d,]+) total pieces", text),
            "subtotal": _number(r"\$\s*(\d[\d,]*(?:\.\d+)?)\s*\n\s*Subtotal of available parts", text, float)}


def parse_bag(text: str) -> dict:
    """The number of items in the bag and the order subtotal; anything not found is None."""
    return {"items": _number(r"My Shopping Bag \((\d+)\)", text),
            "subtotal": _number(r"Order Subtotal:\s*\$\s*(\d[\d,]*(?:\.\d+)?)", text, float)}


# ---------------------------------------------------------------------------------------------------- browser steps
def _add_list(page, path: Path, copies: int, ms: float) -> ListResult:
    """Upload one list and add it to the bag. A failure is returned, not raised."""
    r = ListResult(path.name)
    step = "opening the upload page"
    try:
        page.goto(UPLOAD_URL, wait_until="domcontentloaded", timeout=ms)
        page.wait_for_selector(FILE_INPUT, state="attached", timeout=ms)
        page.wait_for_timeout(1500)  # the input is there before the page listens to it
        step = "uploading the file"
        page.locator(FILE_INPUT).first.set_input_files(str(path), timeout=ms)
        page.wait_for_url(re.compile("file_id="), timeout=ms)
        step = "reading the match result"
        page.get_by_text(path.name).first.wait_for(timeout=ms)
        page.wait_for_timeout(1500)
        match = parse_match(page.inner_text("body", timeout=ms))
        r.pieces, r.subtotal = match["pieces"], match["subtotal"]
        r.available, r.not_available = match["available"], match["not_available"]
        step = "opening the Add to Bag dialog"
        page.locator(ADD_TO_BAG).first.click(timeout=ms)
        page.get_by_text(COPIES_QUESTION).wait_for(timeout=ms)
        page.wait_for_timeout(700)
        if copies != 1:
            step = f"setting the number of copies to {copies}"
            box = page.locator(COPIES_INPUT).last
            box.fill(str(copies), timeout=ms)
            if box.input_value(timeout=ms) != str(copies):
                raise RuntimeError("the page did not keep the number")
        step = "confirming Add to Bag (check the bag: the list may or may not be in it)"
        page.locator(ADD_TO_BAG).last.click(timeout=ms)
        page.get_by_text(COPIES_QUESTION).wait_for(state="hidden", timeout=ms)
        page.wait_for_timeout(1500)
        r.ok = True
    except Exception as e:  # Playwright's errors cannot be named here without importing it
        r.error = f"{step}: {' '.join(str(e).split())[:200]}"
    return r


def _fill(page, files: list[Path], copies: int, ms: float) -> FillResult:
    result = FillResult([_add_list(page, f, copies, ms) for f in files])
    try:
        page.goto(BAG_URL, wait_until="domcontentloaded", timeout=ms)
        page.get_by_text("My Shopping Bag").first.wait_for(timeout=ms)
        page.wait_for_timeout(5000)  # the lists and totals load after the heading
        bag = parse_bag(page.inner_text("body", timeout=ms))
        result.bag_items, result.bag_subtotal = bag["items"], bag["subtotal"]
    except Exception as e:
        result.bag_error = f"reading the bag page: {' '.join(str(e).split())[:200]}"
    return result


def _fill_in_new_browser(files: list[Path], profile_dir: Path, copies: int, ms: float,
                         on_done: Callable[[FillResult], None] | None) -> FillResult:
    """Start a visible Chromium on its own profile (the bag is kept there) and wait until the person closes it."""
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError:
        raise PlaywrightMissing(INSTALL_HINT) from None
    profile_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        try:
            context = p.chromium.launch_persistent_context(str(profile_dir), headless=False, viewport=None,
                                                           args=["--window-size=1400,950"])
        except Error as e:
            raise RuntimeError("could not start Chromium (install it with `playwright install chromium`, and close any window "
                               f"still using {profile_dir}): {' '.join(str(e).split())[:300]}") from None
        result = _fill(context.pages[0] if context.pages else context.new_page(), files, copies, ms)
        if on_done:
            on_done(result)
        try:
            while context.pages:  # time.sleep would not let Playwright see the window close
                context.pages[0].wait_for_event("close", timeout=0)
        except (Error, KeyboardInterrupt):
            pass
    return result


def fill_bag(order_dir: str | Path, *, profile_dir: str | Path, copies: int = 1, page=None, timeout: float = TIMEOUT,
             on_done: Callable[[FillResult], None] | None = None) -> FillResult:
    """Add every list of an order folder to the Brickwith bag and stop on the bag page.

    With no `page`, a visible browser is started; `on_done` is called with the result while it is still open, and this returns
    only after the person closes it. A given `page` is used as it is and left open.
    """
    if copies < 1:
        raise ValueError(f"copies must be 1 or more, not {copies}")
    files = [f.resolve() for f in list_files(order_dir)]
    if page is None:
        return _fill_in_new_browser(files, Path(profile_dir).expanduser(), copies, timeout * 1000, on_done)
    result = _fill(page, files, copies, timeout * 1000)
    if on_done:
        on_done(result)
    return result


# ---------------------------------------------------------------------------------------------------- command
def default_profile() -> Path:
    """The browser profile folder, under the user's cache folder."""
    if sys.platform == "darwin":
        cache = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32":
        cache = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "brickmagination" / "brickwith-profile"


def _table(result: FillResult) -> str:
    def money(x: float | None) -> str:
        return "?" if x is None else f"${x:,.2f}"

    lines = [f"{'list':40} {'pieces':>7} {'subtotal':>10}"]
    for r in result.lists:
        line = f"{r.name:40} {'?' if r.pieces is None else r.pieces:>7} {money(r.subtotal):>10}"
        if not r.ok:
            line += f"  FAILED while {r.error}"
        elif r.not_available:
            line += f"  WARNING: {r.not_available} not available, only the available pieces were added"
        lines.append(line)
    if result.bag_error:
        lines.append(f"Bag not read: failed while {result.bag_error}")
    else:
        items = "?" if result.bag_items is None else result.bag_items
        lines.append(f"Bag: {items} item(s), order subtotal {money(result.bag_subtotal)}")
    lines.append("The browser window stays open: sign in, check the bag and pay yourself. This command ends when you close the "
                 "window (Ctrl-C closes it too).")
    return "\n".join(lines)


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("order_dir", nargs="?", default=str(DEFAULT_OUT),
                    help="folder of part lists made by `order` (default: %(default)s)")
    ap.add_argument("--copies", type=int, default=1, metavar="N", help="copies of each list (default: %(default)s)")
    ap.add_argument("--profile", default=str(default_profile()), metavar="DIR",
                    help="browser profile folder, where the bag is kept (default: %(default)s)")


def run_order_fill(args: argparse.Namespace) -> int:
    try:
        count = len(list_files(args.order_dir))
        print(f"Opening a browser to upload {count} part list(s) from {args.order_dir} to brickwith.com and add each to the "
              "shopping bag. It stops at the bag, before checkout.", flush=True)
        result = fill_bag(args.order_dir, profile_dir=args.profile, copies=args.copies,
                          on_done=lambda r: print(_table(r), flush=True))
    except (OSError, ValueError, RuntimeError) as e:
        print(e if isinstance(e, PlaywrightMissing) else f"brickmagination order-fill: {e}", file=sys.stderr)
        return 1
    return 0 if result.ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="brickmagination order-fill",
                                 description="Add Brickwith part lists to the shopping bag in a browser; stops before checkout.")
    add_arguments(ap)
    return run_order_fill(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
