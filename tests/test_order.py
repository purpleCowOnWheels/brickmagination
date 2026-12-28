"""Order writer: offline, with made-up part lists."""

import pytest

from brickmagination import cli, order, skill
from brickmagination.order import Line


def write(tmp_path, text, name="parts.csv"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_reads_codes_names_and_aliases(tmp_path):
    path = write(tmp_path, "\ufeffPART,Color,QTY,Bag\n3001,4,2,walls\n\n3023B,Reddish  BROWN,3,\n , , , \n3004,reddish_brown,1,roof\n")
    assert order.read_parts_csv(path) == [Line("3001", 4, 2, "walls"), Line("3023b", 70, 3, ""), Line("3004", 70, 1, "roof")]


def test_reads_without_a_group_column(tmp_path):
    path = write(tmp_path, "part,colour,quantity\n3001,red,1\n")
    assert order.read_parts_csv(path) == [Line("3001", 4, 1)]


@pytest.mark.parametrize("text, line, what", [
    ("part,colour,quantity\n3001,4,1\n3001,zorp,1\n", 3, "unknown colour 'zorp'"),
    ("part,colour,quantity\n3001,99999,1\n", 2, "unknown colour"),
    ("part,colour,quantity\n3001,16,1\n", 2, "unknown colour"),
    ("part,colour,quantity\n\n3001,4,0\n", 3, "positive whole number"),
    ("part,colour,quantity\n3001,4,-2\n", 2, "positive whole number"),
    ("part,colour,quantity\n3001,4,1.5\n", 2, "positive whole number"),
    ("part,colour,quantity\n,4,1\n", 2, "missing part"),
    ("part,colour,quantity\n3001,4\n", 2, "missing quantity"),
    ("part,quantity\n3001,1\n", 1, "missing column colour or color"),
    ("colour,qty\n4,1\n", 1, "missing column part"),
    ("part,colour\n3001,4\n", 1, "missing column quantity or qty"),
    ("", 1, "missing column part"),
])
def test_bad_input_names_the_line(tmp_path, text, line, what):
    with pytest.raises(ValueError, match=f"line {line}: .*{what}"):
        order.read_parts_csv(write(tmp_path, text))


LINES = [
    Line("3001", 4, 2, "Front wall!"),
    Line("3023b", 1, 1),
    Line("3001", 4, 3, "Front wall!"),
    Line("3001", 1, 1, "Front wall!"),
    Line("99999", 4, 1),
]


def test_group_by_group_merges_and_keeps_order():
    assert order.group_lines(LINES) == {
        "Front wall!": [Line("3001", 4, 5, "Front wall!"), Line("3001", 1, 1, "Front wall!")],
        "order": [Line("3023b", 1, 1, "order"), Line("99999", 4, 1, "order")],
    }


def test_group_by_all_part_and_part_colour():
    assert [(x.part, x.colour, x.qty) for x in order.group_lines(LINES, "all")["order"]] == [
        ("3001", 4, 5), ("3023b", 1, 1), ("3001", 1, 1), ("99999", 4, 1)]
    assert list(order.group_lines(LINES, "part")) == ["brick 2x4", "plate 1x2", "99999"]
    assert list(order.group_lines(LINES, "part-colour")) == [
        "brick 2x4 red", "plate 1x2 blue", "brick 2x4 blue", "99999 red"]


def test_unknown_grouping_names_the_valid_ones():
    with pytest.raises(ValueError, match="group, all, part, part-colour"):
        order.group_lines(LINES, "bag")


def test_part_mapping():
    assert order.rebrickable_part("3023b") == "3023"
    assert order.rebrickable_part("3665a") == "3665"
    for part in ("3001", "3070b", "3040b", "99999"):
        assert order.rebrickable_part(part) == part


def test_writes_exact_files(tmp_path):
    out = tmp_path / "new" / "out"
    res = order.write_order(LINES, out)
    assert res.out_dir == out and res.files == [out / "01_front_wall.csv", out / "02_order.csv"]
    assert res.summary == out / "order_summary.csv"
    assert (res.groups, res.lines, res.pieces) == (2, 4, 8)
    assert res.files[0].read_bytes() == b"Part,Color,Quantity\n3001,4,5\n3001,1,1\n"
    assert res.files[1].read_bytes() == b"Part,Color,Quantity\n3023,1,1\n99999,4,1\n"
    assert res.summary.read_text() == (
        "list_file,group,part,colour,colour_code,quantity\n"
        "01_front_wall.csv,Front wall!,3001,red,4,5\n"
        "01_front_wall.csv,Front wall!,3001,blue,1,1\n"
        "02_order.csv,order,3023,blue,1,1\n"
        "02_order.csv,order,99999,red,4,1\n")


def test_rows_sorted_and_aliases_merged_in_the_file(tmp_path):
    lines = [Line("3023b", 4, 1), Line("3005", 4, 3), Line("3004", 15, 3), Line("3004", 1, 3), Line("3023", 4, 4)]
    res = order.write_order(lines, tmp_path)
    assert res.files[0].read_text() == "Part,Color,Quantity\n3023,4,5\n3004,1,3\n3004,15,3\n3005,4,3\n"
    assert (res.lines, res.pieces) == (4, 14)


def test_replaces_an_earlier_order_and_nothing_else(tmp_path):
    order.write_order(LINES, tmp_path, "part-colour")
    for name in ("notes.txt", "parts.csv", "2024_notes.csv"):
        (tmp_path / name).write_text("keep")
    (tmp_path / "03_folder.csv").mkdir()
    order.write_order([Line("3001", 4, 1)], tmp_path, "all")
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "01_order.csv", "03_folder.csv", "2024_notes.csv", "notes.txt", "order_summary.csv", "parts.csv"]


def test_empty_order_is_an_error_and_keeps_the_old_one(tmp_path):
    order.write_order(LINES, tmp_path)
    with pytest.raises(ValueError, match="empty"):
        order.write_order([], tmp_path)
    assert (tmp_path / "01_front_wall.csv").exists()


@pytest.mark.parametrize("main", [order.main, lambda a: cli.main(["order", *a]), lambda a: skill.main(["order", *a])])
def test_command(tmp_path, capsys, main):
    parts = write(tmp_path, "part,colour,qty,group\n3001,red,2,a\n3005,blue,1,b\n")
    out = tmp_path / "out"
    assert main(["--parts", str(parts), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "2 part list(s), 2 line(s), 3 piece(s)" in text and str(out) in text and "separate bag" in text
    assert (out / "01_a.csv").exists() and (out / "02_b.csv").exists()


@pytest.mark.parametrize("text", ["part,colour,quantity\n3001,zorp,1\n", "part,colour,quantity\n", None])
def test_command_bad_input_exits_1(tmp_path, capsys, text):
    path = tmp_path / "parts.csv" if text is None else write(tmp_path, text)
    assert order.main(["--parts", str(path), "--out", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("brickmagination order: ") and "Traceback" not in err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("ldraw, rebrickable", [(353, 1050), (330, 326), (326, 158), (37, 45), (57, 182), (43, 41)])
def test_colour_ids_are_mapped_in_the_list_and_not_in_the_summary(tmp_path, ldraw, rebrickable):
    res = order.write_order([Line("3001", ldraw, 1)], tmp_path)
    assert res.files[0].read_text() == f"Part,Color,Quantity\n3001,{rebrickable},1\n"  # once: 330 gives 326, not 158
    assert res.summary.read_text().splitlines()[1].endswith(f",{ldraw},1")


def test_other_colours_pass_through(tmp_path):
    res = order.write_order([Line("3001", c, 1) for c in (0, 4, 15, 71)], tmp_path)
    assert res.files[0].read_text() == "Part,Color,Quantity\n3001,0,1\n3001,4,1\n3001,15,1\n3001,71,1\n"
    assert len(order.REBRICKABLE_COLOURS) == 6


def test_rebrickable_colour_id_overrides_the_lookup(tmp_path):
    res = order.write_order([Line("3001", 353, 1, rb_colour=7), Line("3005", 45, 1, rb_colour=0)], tmp_path)
    assert res.files[0].read_text() == "Part,Color,Quantity\n3001,7,1\n3005,0,1\n"
    assert res.summary.read_text().splitlines()[1].endswith(",353,1")


def test_lines_merge_only_when_the_written_colour_is_the_same(tmp_path):
    lines = [Line("3001", 45, 1, rb_colour=100), Line("3001", 45, 2, rb_colour=200), Line("3001", 37, 4), Line("3001", 45, 8)]
    res = order.write_order(lines, tmp_path)  # 37 is written as 45, and so is LDraw 45 with no ID of its own
    assert res.files[0].read_text() == "Part,Color,Quantity\n3001,45,12\n3001,200,2\n3001,100,1\n"
    assert (res.lines, res.pieces) == (3, 15)


@pytest.mark.parametrize("by", order.BY_CHOICES)
def test_rebrickable_colour_id_survives_grouping(by):
    lines = [Line("3001", 45, 1, rb_colour=100), Line("3001", 45, 2, rb_colour=200), Line("3001", 45, 3, rb_colour=100)]
    (group,) = order.group_lines(lines, by).values()
    assert [(x.rb_colour, x.qty) for x in group] == [(100, 4), (200, 2)]
