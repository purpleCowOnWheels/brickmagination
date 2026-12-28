"""Ordering an official set. Offline: the "Rebrickable responses" are a small made-up fixture written to a cache folder."""

import json

import pytest

from brickmagination import cli, inventory as inv, order, providers, skill
from brickmagination.order import Line
from brickmagination.order_set import lines_from_set


def part(num, colour, qty, ldcolour=None, spare=False):
    """One row shaped like a Rebrickable set-parts result."""
    ext = {"LDraw": {"ext_ids": [ldcolour]}} if ldcolour is not None else {}
    return {"part": {"part_num": num, "name": num, "external_ids": {"LDraw": [num]}},
            "color": {"id": 0, "name": colour, "external_ids": ext}, "quantity": qty, "is_spare": spare}


SET = [
    part("3001", "Red", 4, 4),
    part("3001", "Red", 2, 4),
    part("3001", "Red", 1, 4, spare=True),
    part("3069BPR0001", "White", 2, 15),       # printed, upper case: kept, lower-cased
    part("3703", "Coral", 1, 353),             # technic: kept, unlike `inventory`
    part("3023", "Tan", 5, 19),                # stays the Rebrickable number
    part("3005", "Zorp", 3),                   # colour with no LDraw code
    part("3004", "[No Color]", 1, 16),         # placeholder colour
]


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    """A working folder with set 11111-1 cached, no key and no network."""
    def no_network(*a, **k):
        raise AssertionError("the tests must not call the network")

    monkeypatch.setattr(providers, "open_url", no_network)
    monkeypatch.setattr(providers, "load_var", lambda var: "")
    monkeypatch.chdir(tmp_path)
    sets = tmp_path / "inventory" / "cache" / "sets"
    sets.mkdir(parents=True)
    (sets / "11111-1.json").write_text(json.dumps({"set_num": "11111-1", "results": SET}))


def test_lines_exclude_spares_sum_quantities_and_report_colours():
    skipped = []
    assert lines_from_set("11111", skipped=skipped) == [
        Line("3001", 4, 6), Line("3069bpr0001", 15, 2), Line("3703", 353, 1), Line("3023", 19, 5)]
    assert [(r.part_num, r.colour, r.quantity) for r in skipped] == [("3005", "Zorp", 3), ("3004", "[No Color]", 1)]


def test_missing_key_is_a_clear_error():
    with pytest.raises(inv.InventoryError, match="REBRICKABLE_API_KEY"):
        lines_from_set("22222-1")


@pytest.mark.parametrize("main", [order.main, lambda a: cli.main(["order", *a]), lambda a: skill.main(["order", *a])])
def test_command(tmp_path, capsys, main):
    assert main(["--set", "11111-1", "--out", "out"]) == 0
    text = capsys.readouterr().out
    assert "1 part list(s), 4 line(s), 14 piece(s)" in text
    for needle in ("Spare parts", "Minifigures", "Printed parts and stickers", "2 part(s), 4 piece(s)", "3005 Zorp x3"):
        assert needle in text, needle
    assert (tmp_path / "out" / "01_order.csv").read_text() == (
        "Part,Color,Quantity\n3001,4,6\n3023,19,5\n3069bpr0001,15,2\n3703,1050,1\n")


@pytest.mark.parametrize("num, what", [("22222-1", "REBRICKABLE_API_KEY"), ("nope", "is not a set number")])
def test_command_errors_exit_1(tmp_path, capsys, num, what):
    assert order.main(["--set", num, "--out", "out"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("brickmagination order: ") and what in err and "Traceback" not in err
    assert not (tmp_path / "out").exists()


def test_needs_exactly_one_source(capsys):
    for argv in ([], ["--set", "11111-1", "--parts", "x.csv"]):
        with pytest.raises(SystemExit):
            order.main(argv)
