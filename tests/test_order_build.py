"""Order lines from a model file or a run folder: offline, no LPub3D."""

import runpy
import shutil
from pathlib import Path

import pytest

from brickmagination import order, order_build
from brickmagination.instructions import order_steps
from brickmagination.order import Line
from brickmagination.order_build import auto_bags, bag_of_step, lines_from_model, lines_from_run

ROT = "1 0 0 0 1 0 0 0 1"


def ref(colour, name):
    return f"1 {colour} 0 0 0 {ROT} {name}"


def counts(lines):
    return {(x.part, x.colour): x.qty for x in lines}


MPD = "\n".join([
    "0 FILE main.ldr", "0 main", ref(4, "3001.dat"), ref(1, "Side Wall.ldr"), ref(2, "side wall.ldr"), "0 NOFILE",
    "0 FILE side wall.ldr", ref(16, "3023B.dat"), ref(15, "3004.dat"), ref(16, "corner.ldr"), "0 NOFILE",
    "0 FILE corner.ldr", ref(16, "3005.dat"), ref(16, "3005.dat"), "0 NOFILE",
    "0 FILE unused.ldr", ref(4, "9999.dat"), "0 NOFILE", ""])


def test_model_expands_sub_files_and_inherits_colour(tmp_path):
    path = tmp_path / "m.mpd"
    path.write_text(MPD)
    assert counts(lines_from_model(path)) == {
        ("3001", 4): 1, ("3023b", 1): 1, ("3023b", 2): 1, ("3004", 15): 2, ("3005", 1): 2, ("3005", 2): 2}
    assert all(x.group == "" for x in lines_from_model(path))


def test_plain_ldr_without_a_file_line(tmp_path):
    path = tmp_path / "m.ldr"
    path.write_text(f"0 title\n{ref(4, '3001.dat')}\n0 STEP\n{ref(4, '3001.dat')}\n")
    assert lines_from_model(path) == [Line("3001", 4, 2)]


@pytest.mark.parametrize("text, what", [
    ("", "no placed parts"),
    (ref(4, "missing.ldr"), "not in the file"),
    (ref(16, "3001.dat"), "nothing to inherit"),
    (f"0 FILE a.ldr\n{ref(4, 'b.ldr')}\n0 FILE b.ldr\n{ref(4, 'a.ldr')}\n", "includes itself"),
])
def test_model_errors(tmp_path, text, what):
    path = tmp_path / "m.mpd"
    path.write_text(text)
    with pytest.raises(ValueError, match=what):
        lines_from_model(path)


@pytest.mark.parametrize("pieces, bags, expected", [
    ([4, 4, 4, 4], 2, [1, 1, 2, 2]),
    ([4, 4, 4, 4], 1, [1, 1, 1, 1]),
    ([1, 1, 1], 3, [1, 2, 3]),
    ([5, 5], 7, [1, 2]),
    ([20, 1, 1, 1], 3, [1, 2, 2, 3]),
    ([1, 1, 1, 20], 3, [1, 1, 2, 3]),
    ([], 3, []),
])
def test_bag_of_step(pieces, bags, expected):
    assert bag_of_step(pieces, bags) == expected


def test_bag_of_step_uses_every_bag_in_order():
    pieces = [(7 * i) % 9 + 1 for i in range(40)]
    for bags in range(1, 41):
        out = bag_of_step(pieces, bags)
        assert out == sorted(out) and set(out) == set(range(1, bags + 1))


@pytest.mark.parametrize("bags", [0, -1])
def test_bags_below_one(tmp_path, bags):
    with pytest.raises(ValueError, match="at least 1"):
        bag_of_step([1], bags)
    with pytest.raises(ValueError, match="at least 1"):
        lines_from_run(tmp_path, bags)


DUCK = Path(__file__).resolve().parents[1] / "examples" / "duck" / "build.py"


def duck():
    return runpy.run_path(str(DUCK))["build"]()


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    shutil.copy(DUCK, d / "build.py")
    duck().write(d / "model.mpd")
    return d


def test_run_in_one_group(run_dir):
    lines = lines_from_run(run_dir)
    assert {x.group for x in lines} == {""}
    assert sum(x.qty for x in lines) == len(order_steps(duck())[0])


def test_run_bags_follow_the_instruction_steps(run_dir):
    flat, steps = order_steps(duck())
    bags = bag_of_step([len(s.parts) for s in steps], 3)
    expected = {}
    for bag, step in zip(bags, steps):
        for i in step.parts:
            key = f"bag {bag}", flat[i].stem.lower(), flat[i].color
            expected[key] = expected.get(key, 0) + 1
    lines = lines_from_run(run_dir, 3)
    assert {(x.group, x.part, x.colour): x.qty for x in lines} == expected
    assert list(dict.fromkeys(x.group for x in lines)) == ["bag 1", "bag 2", "bag 3"]
    whole = {}
    for x in lines:
        whole[x.part, x.colour] = whole.get((x.part, x.colour), 0) + x.qty
    assert whole == counts(lines_from_run(run_dir))
    assert not (run_dir / "palette.json").exists()  # the run folder is not written to


def test_run_without_a_usable_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="model.mpd"):
        lines_from_run(tmp_path)
    with pytest.raises(FileNotFoundError, match="build.py"):
        lines_from_run(tmp_path, 2)
    (tmp_path / "build.py").write_text("def build():\n    raise ValueError('broken')\n")
    with pytest.raises(RuntimeError, match="no usable model"):
        lines_from_run(tmp_path, 2)


def test_run_does_not_run_a_rejected_script(tmp_path):
    (tmp_path / "build.py").write_text("import os\n\ndef build():\n    pass\n")
    with pytest.raises(RuntimeError, match="build.py not run"):
        lines_from_run(tmp_path, 2)


def test_command_run_with_bags(run_dir, tmp_path, capsys):
    out = tmp_path / "out"
    assert order.main(["--run", str(run_dir), "--bags", "2", "--out", str(out)]) == 0
    assert "2 part list(s)" in capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == ["01_bag_1.csv", "02_bag_2.csv", "order_summary.csv"]


def test_command_model(tmp_path, capsys):
    path = tmp_path / "m.mpd"
    path.write_text(MPD)
    assert order.main(["--model", str(path), "--out", str(tmp_path / "out")]) == 0
    assert "9 piece(s)" in capsys.readouterr().out


@pytest.mark.parametrize("source", ["--model", "--parts"])
def test_command_bags_needs_run(tmp_path, capsys, source):
    assert order.main([source, "x", "--bags", "2", "--out", str(tmp_path / "out")]) == 1
    assert "--bags only works with --run" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("argv", [[], ["--run", "a", "--model", "b"]])
def test_command_takes_exactly_one_source(argv):
    with pytest.raises(SystemExit):
        order.main(argv)


def test_command_bad_run_exits_1(tmp_path, capsys):
    assert order.main(["--run", str(tmp_path), "--out", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("brickmagination order: ") and "Traceback" not in err


# ---------------------------------------------------------------- automatic bag count

@pytest.mark.parametrize("pieces, bags", [(0, 1), (148, 1), (175, 1), (200, 1), (201, 2), (250, 2), (300, 2), (400, 3),
                                          (1000, 7)])
def test_auto_bags(pieces, bags):
    assert auto_bags(pieces) == bags


def test_auto_bags_target_size():
    assert (auto_bags(40, 30), auto_bags(41, 30), auto_bags(90, 30)) == (1, 2, 3)


@pytest.mark.parametrize("args, what", [((10, 0), "bag pieces"), ((-1,), "negative")])
def test_auto_bags_errors(args, what):
    with pytest.raises(ValueError, match=what):
        auto_bags(*args)


@pytest.fixture
def no_build(monkeypatch):
    monkeypatch.setattr(order_build.subprocess, "run", lambda *a, **k: pytest.fail("build.py must not run"))


@pytest.mark.parametrize("argv", [[], ["--bags", "auto"], ["--bags", "1"], ["--bag-pieces", "1000"]])
def test_command_one_bag_does_not_run_the_script(run_dir, tmp_path, capsys, no_build, argv):
    out = tmp_path / "out"
    assert order.main(["--run", str(run_dir), "--out", str(out), *argv]) == 0
    text = capsys.readouterr().out
    assert "1 part list(s)" in text and ("1 bag (set" if "1" in argv else "1 bag (automatic)") in text
    assert sorted(p.name for p in out.iterdir()) == ["01_order.csv", "order_summary.csv"]


@pytest.mark.parametrize("by", ["all", "part", "part-colour"])
def test_command_other_grouping_without_a_number_does_not_run_the_script(run_dir, tmp_path, capsys, no_build, by):
    argv = ["--run", str(run_dir), "--by", by, "--bag-pieces", "1", "--out", str(tmp_path / "out")]
    assert order.main(argv) == 0
    assert "bag (" not in capsys.readouterr().out


@pytest.mark.parametrize("argv", [[], ["--bags", "auto"]])
def test_command_automatic_bags(run_dir, tmp_path, capsys, argv):
    size = len(order_steps(duck())[0]) // 3
    bags = auto_bags(len(order_steps(duck())[0]), size)
    assert bags > 1
    out = tmp_path / "out"
    assert order.main(["--run", str(run_dir), "--bag-pieces", str(size), "--out", str(out), *argv]) == 0
    text = capsys.readouterr().out
    assert f"{bags} part list(s)" in text and f"{bags} bags (automatic, about " in text


def test_command_a_number_ignores_bag_pieces(run_dir, tmp_path, capsys):
    argv = ["--run", str(run_dir), "--bags", "2", "--bag-pieces", "1", "--out", str(tmp_path / "out")]
    assert order.main(argv) == 0
    assert "2 bags (set with --bags)" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["--bags", "0"], ["--bags", "lots"], ["--bags", "1.5"], ["--bag-pieces", "0"]])
def test_command_bad_bag_values(run_dir, tmp_path, capsys, no_build, argv):
    assert order.main(["--run", str(run_dir), "--out", str(tmp_path / "out"), *argv]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"brickmagination order: {argv[0]} must be") and "Traceback" not in err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("option", [["--bags", "1"], ["--bags", "auto"], ["--bag-pieces", "150"]])
def test_command_bag_options_need_run(tmp_path, capsys, option):
    path = tmp_path / "m.mpd"
    path.write_text(MPD)
    argv = ["--model", str(path), "--out", str(tmp_path / "out")]
    assert order.main([*argv, *option]) == 1
    assert f"{option[0]} only works with --run" in capsys.readouterr().err
    assert order.main(argv) == 0  # without them nothing changes
    assert "bag (" not in capsys.readouterr().out


def test_command_automatic_without_a_build_script_is_one_bag(run_dir, tmp_path, capsys, no_build):
    run = tmp_path / "run"
    run.mkdir()
    (run / "model.mpd").write_text(ref(4, "3001.dat") + "\n" + "\n".join([ref(1, "3005.dat")] * 250) + "\n")
    out = tmp_path / "out"
    assert order.main(["--run", str(run), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "1 part list(s)" in text and "251 piece(s)" in text
    assert text.count("Written as 1 bag: the folder has no build script") == 1 and "(automatic" not in text
    assert sorted(p.name for p in out.iterdir()) == ["01_order.csv", "order_summary.csv"]


def test_command_bags_without_a_build_script_is_an_error(run_dir, tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    shutil.copy(run_dir / "model.mpd", run / "model.mpd")
    assert order.main(["--run", str(run), "--bags", "2", "--out", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert "splitting into bags needs the folder's build.py" in err and "--bags 1 writes a single list" in err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("script, what", [("def build():\n    raise ValueError('broken')\n", "no usable model"),
                                          ("import os\n\ndef build():\n    pass\n", "build.py not run")])
def test_command_automatic_does_not_hide_a_bad_build_script(run_dir, tmp_path, capsys, script, what):
    run = tmp_path / "run"
    run.mkdir()
    shutil.copy(run_dir / "model.mpd", run / "model.mpd")
    (run / "build.py").write_text(script)
    assert order.main(["--run", str(run), "--bag-pieces", "1", "--out", str(tmp_path / "out")]) == 1
    assert what in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
