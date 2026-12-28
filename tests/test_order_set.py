"""Ordering an official set. Offline: the "Rebrickable responses" are a small made-up fixture written to a cache folder."""

import json
from pathlib import Path

import pytest

from brickmagination import cli, inventory as inv, order, providers, skill
from brickmagination.order import Line
from brickmagination.order_set import lines_from_set


def part(num, colour, rb, qty, ldcolour=None, spare=False):
    """One row shaped like a Rebrickable set-parts result."""
    ext = {"LDraw": {"ext_ids": [ldcolour]}} if ldcolour is not None else {}
    return {"part": {"part_num": num, "name": num, "external_ids": {"LDraw": [num]}},
            "color": {"id": rb, "name": colour, "external_ids": ext}, "quantity": qty, "is_spare": spare}


SET = [
    part("3001", "Red", 4, 4, 4),
    part("3001", "Red", 4, 2, 4),
    part("3001", "Red", 4, 1, 4, spare=True),
    part("3069BPR0001", "White", 15, 2, 15),     # printed, upper case: kept, lower-cased
    part("3703", "Coral", 1050, 1, 353),         # technic: kept, unlike `inventory`
    part("3023", "Tan", 19, 5, 19),              # stays the Rebrickable number
    part("3024", "Made-up Pink", 1234, 3, 45),   # LDraw 45 is also another colour's Rebrickable ID
    part("3005", "Zorp", 900, 3),                # colour with no LDraw code
    part("3004", "[No Color]", 9999, 1, 16),     # placeholder colour
]


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    """A working folder with set 11111-1 cached, no key and no network."""
    def no_network(*a, **k):
        raise AssertionError("the tests must not call the network")

    monkeypatch.setattr(providers, "open_url", no_network)
    monkeypatch.setattr(providers, "load_var", lambda var: "")
    monkeypatch.chdir(tmp_path)
    cache("11111-1", SET)


def cache(num, rows):
    sets = Path("inventory") / "cache" / "sets"
    sets.mkdir(parents=True, exist_ok=True)
    (sets / f"{num}.json").write_text(json.dumps({"set_num": num, "results": rows}))


def test_lines_exclude_spares_sum_quantities_and_report_colours():
    skipped = []
    assert lines_from_set("11111", skipped=skipped) == [
        Line("3001", 4, 6, rb_colour=4), Line("3069bpr0001", 15, 2, rb_colour=15), Line("3703", 353, 1, rb_colour=1050),
        Line("3023", 19, 5, rb_colour=19), Line("3024", 45, 3, rb_colour=1234)]
    assert [(r.part_num, r.colour, r.quantity) for r in skipped] == [("3005", "Zorp", 3), ("3004", "[No Color]", 1)]


def test_missing_key_is_a_clear_error():
    with pytest.raises(inv.InventoryError, match="REBRICKABLE_API_KEY"):
        lines_from_set("22222-1")


@pytest.mark.parametrize("main", [order.main, lambda a: cli.main(["order", *a]), lambda a: skill.main(["order", *a])])
def test_command(tmp_path, capsys, main):
    assert main(["--set", "11111-1", "--out", "out"]) == 0
    text = capsys.readouterr().out
    assert "1 part list(s), 5 line(s), 17 piece(s)" in text
    for needle in ("Spare parts", "Minifigures", "Printed parts and stickers", "2 part(s), 4 piece(s)", "3005 Zorp x3"):
        assert needle in text, needle
    assert (tmp_path / "out" / "01_order.csv").read_text() == (
        "Part,Color,Quantity\n3001,4,6\n3023,19,5\n3024,1234,3\n3069bpr0001,15,2\n3703,1050,1\n")


@pytest.mark.parametrize("num, what", [("22222-1", "REBRICKABLE_API_KEY"), ("nope", "is not a set number")])
def test_command_errors_exit_1(tmp_path, capsys, num, what):
    assert order.main(["--set", num, "--out", "out"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("brickmagination order: ") and what in err and "Traceback" not in err
    assert not (tmp_path / "out").exists()


def test_every_part_skipped_says_how_many_and_why(tmp_path, capsys):
    cache("33333-1", [part("3005", "Zorp", 900, 3), part("3004", "[No Color]", 9999, 1, 16)])
    assert order.main(["--set", "33333-1", "--out", "out"]) == 1
    err = capsys.readouterr().err
    assert "every part of the set was skipped" in err and "no LDraw colour code: 2 part(s), 4 piece(s)" in err
    assert not (tmp_path / "out").exists()


def test_needs_exactly_one_source(capsys):
    for argv in ([], ["--set", "11111-1", "--parts", "x.csv"]):
        with pytest.raises(SystemExit):
            order.main(argv)
