"""order-fill, offline: the page is faked, so no browser is started and nothing is sent anywhere."""

import ast
import sys
from pathlib import Path

import pytest

from brickmagination import order_browser as ob

MATCH = """01_walls.csv
Available for Purchase (7)
Not Available (0)
7 items, 1,257 total pieces
$12.90
Subtotal of available parts
"""
BAG = "My Shopping Bag (2)\n01_walls.csv\n$12.90\nTotal Weight\nOrder Subtotal:\n$1,025.80\n"


class FakeLocator:
    def __init__(self, page, selector):
        self.page, self.selector, self.which = page, selector, None

    @property
    def first(self):
        self.which = "first"
        return self

    @property
    def last(self):
        self.which = "last"
        return self

    def click(self, timeout):
        self.page.calls.append(("click", self.selector, self.which))

    def set_input_files(self, path, timeout):
        self.page.current = Path(path).name
        self.page.calls.append(("upload", self.page.current))

    def fill(self, value, timeout):
        self.page.value = value
        self.page.calls.append(("fill", self.selector, value))

    def input_value(self, timeout):
        return self.page.value

    def wait_for(self, **kw):
        pass


class FakePage:
    def __init__(self, texts=None, timeouts=()):
        self.texts, self.timeouts, self.calls, self.current, self.url = texts or {}, timeouts, [], None, ""

    def goto(self, url, **kw):
        self.url = url
        self.calls.append(("goto", url))

    def wait_for_selector(self, selector, **kw):
        pass

    def wait_for_timeout(self, ms):
        pass

    def wait_for_url(self, pattern, timeout):
        if self.current in self.timeouts:
            raise TimeoutError("Timeout 30000ms exceeded.")

    def get_by_text(self, text):
        return FakeLocator(self, text)

    def locator(self, selector):
        return FakeLocator(self, selector)

    def inner_text(self, selector, **kw):
        return BAG if self.url == ob.BAG_URL else self.texts.get(self.current, MATCH)


@pytest.fixture
def order_dir(tmp_path):
    for name in ("02_roof.csv", "01_walls.csv", "100_extra.csv", "order_summary.csv", "notes.csv"):
        (tmp_path / name).write_text("Part,Color,Quantity\n")
    return tmp_path


def test_list_files_in_order_without_the_summary(order_dir):
    assert [p.name for p in ob.list_files(order_dir)] == ["01_walls.csv", "02_roof.csv", "100_extra.csv"]


def test_list_files_empty_or_missing_folder(tmp_path):
    with pytest.raises(ValueError, match="no part lists"):
        ob.list_files(tmp_path)
    with pytest.raises(FileNotFoundError, match="no order folder"):
        ob.list_files(tmp_path / "nowhere")


def test_parse_match():
    assert ob.parse_match(MATCH) == {"available": 7, "not_available": 0, "items": 7, "pieces": 1257, "subtotal": 12.9}
    assert set(ob.parse_match("nothing here").values()) == {None}


def test_parse_bag():
    assert ob.parse_bag(BAG) == {"items": 2, "subtotal": 1025.8}
    assert ob.parse_bag("Your bag is empty") == {"items": None, "subtotal": None}


def test_fill_bag_adds_each_list_then_reads_the_bag(order_dir, tmp_path):
    page = FakePage()
    seen = []
    res = ob.fill_bag(order_dir, profile_dir=tmp_path / "profile", page=page, on_done=seen.append)
    assert res.ok and seen == [res]
    assert [(r.name, r.pieces, r.subtotal, r.available, r.not_available) for r in res.lists][0] == ("01_walls.csv", 1257, 12.9, 7, 0)
    assert [c[1] for c in page.calls if c[0] == "upload"] == ["01_walls.csv", "02_roof.csv", "100_extra.csv"]
    assert [c[1:] for c in page.calls if c[0] == "click"] == [(ob.ADD_TO_BAG, "first"), (ob.ADD_TO_BAG, "last")] * 3
    assert not [c for c in page.calls if c[0] == "fill"]  # one copy is the dialog's default
    assert page.calls[-1] == ("goto", ob.BAG_URL) and (res.bag_items, res.bag_subtotal) == (2, 1025.8)
    assert not (tmp_path / "profile").exists()


def test_fill_bag_sets_copies(order_dir, tmp_path):
    page = FakePage()
    assert ob.fill_bag(order_dir, profile_dir=tmp_path, copies=3, page=page).ok
    assert [c[2] for c in page.calls if c[0] == "fill"] == ["3", "3", "3"]
    with pytest.raises(ValueError):
        ob.fill_bag(order_dir, profile_dir=tmp_path, copies=0, page=page)


def test_unavailable_pieces_are_added_with_a_warning(order_dir, tmp_path):
    page = FakePage(texts={"02_roof.csv": MATCH.replace("Not Available (0)", "Not Available (2)")})
    res = ob.fill_bag(order_dir, profile_dir=tmp_path, page=page)
    assert res.ok and res.lists[1].not_available == 2
    assert "02_roof.csv" in ob._table(res) and "WARNING: 2 not available" in ob._table(res)


def test_a_failed_upload_does_not_stop_the_run(order_dir, tmp_path):
    page = FakePage(timeouts=("02_roof.csv",))
    res = ob.fill_bag(order_dir, profile_dir=tmp_path, page=page)
    assert [r.ok for r in res.lists] == [True, False, True] and not res.ok
    assert res.lists[1].error.startswith("uploading the file: Timeout")
    assert len([c for c in page.calls if c[0] == "click"]) == 4  # nothing added for the failed list
    assert "FAILED while uploading the file" in ob._table(res) and res.bag_items == 2


def test_missing_playwright_says_how_to_install(order_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    assert ob.main([str(order_dir), "--profile", str(tmp_path / "profile")]) == 1
    out = capsys.readouterr()
    assert out.err.strip() == ob.INSTALL_HINT and "before checkout" in out.out


def test_the_only_clicks_are_add_to_bag():
    """Guard: this module must never click Checkout or anything else that is not an Add to Bag button."""
    source = Path(ob.__file__).read_text()
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    clicks = [ast.unparse(n.func) for n in calls if n.func.attr == "click"]
    assert sorted(clicks) == ["page.locator(ADD_TO_BAG).first.click", "page.locator(ADD_TO_BAG).last.click"]
    assert ob.ADD_TO_BAG == 'button:has-text("Add to Bag")'
    other_ways = {"dblclick", "tap", "press", "check", "dispatch_event", "evaluate", "keyboard", "mouse", "type"}
    assert not other_ways & {n.func.attr for n in calls}
    assert len([n for n in calls if n.func.attr == "fill"]) == 1  # the copies count
