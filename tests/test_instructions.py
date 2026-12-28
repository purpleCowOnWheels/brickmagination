"""Step ordering, LDraw emit, and an end-to-end PDF through LPub3D (skipped when LPub3D is absent)."""

import numpy as np
import pytest
from brickagent import check, connections
from pypdf import PdfReader

from brickmagination import lpub
from brickmagination.instructions import (count_parts, count_steps, emit_mpd, make_instructions, order_steps, parts_list,
                                    _bounds)
from brickmagination.order_build import bag_of_step
from brickmagination.samples import bridge, house


@pytest.fixture(scope="module", params=["house", "bridge"])
def built(request):
    model = {"house": house, "bridge": bridge}[request.param]()
    check(model)
    return model


def test_samples_pass_check():
    assert len(check(house())) >= 25


def test_every_part_once(built):
    flat, steps = order_steps(built)
    seen = [i for s in steps for i in s.parts]
    assert sorted(seen) == list(range(len(flat)))


def test_step_cap_respected(built):
    for cap in (3, 8):
        _, steps = order_steps(built, cap)
        assert max(len(s.parts) for s in steps) <= cap


def test_never_before_part_beneath(built):
    """For every connected pair, the part lower down is in the same or an earlier step; never later."""
    flat, steps = order_steps(built, cap=4)
    step_of = {i: n for n, s in enumerate(steps) for i in s.parts}
    bottom = [_bounds(p)[1][1] for p in flat]
    pairs = 0
    for e in connections(built).edges:
        a, b = int(e["a"]), int(e["b"])
        if abs(bottom[a] - bottom[b]) < 0.5:
            continue
        lower, upper = (a, b) if bottom[a] > bottom[b] else (b, a)
        assert step_of[lower] < step_of[upper]  # strictly earlier: a step never holds a part and what it rests on
        pairs += 1
    assert pairs > 0


def test_layers_never_go_backwards(built):
    _, steps = order_steps(built)
    layers = [s.layer for s in steps]
    assert layers == sorted(layers)


def test_no_tiny_remainder_steps():
    """Layers split into even groups, so a 9-part layer is 5+4, not 8+1."""
    from brickmagination.instructions import order_steps as o
    flat, steps = o(house(), cap=8)
    sizes = {}
    for s in steps:
        sizes.setdefault(s.layer, []).append(len(s.parts))
    assert all(max(v) - min(v) <= 1 for v in sizes.values())


def test_bridge_beam_after_both_pillars():
    flat, steps = order_steps(bridge(), cap=2)
    step_of = {i: n for n, s in enumerate(steps) for i in s.parts}
    beam = next(i for i, p in enumerate(flat) if p.stem == "3006")
    pillars = [i for i, p in enumerate(flat) if p.stem == "3003"]
    assert len(pillars) == 4 and all(step_of[i] < step_of[beam] for i in pillars)


def test_emit_counts_and_reparse(built):
    flat, steps = order_steps(built)
    text = emit_mpd(flat, steps, "t")
    assert count_steps(text) == len(steps)
    assert count_parts(text) == len(flat)
    assert "0 !LPUB ASSEM CAMERA_ANGLES GLOBAL 30 45" in text
    plain = emit_mpd(flat, steps, "t", with_steps=False)
    assert count_steps(plain) == 0 and count_parts(plain) == len(flat)


def test_emit_positions_roundtrip(built):
    flat, steps = order_steps(built)
    rows = [ln.split() for ln in emit_mpd(flat, steps, "t").splitlines() if ln.startswith("1 ")]
    order = [i for s in steps for i in s.parts]
    for row, i in zip(rows, order):
        assert int(row[1]) == flat[i].color and row[-1] == f"{flat[i].stem}.dat"
        assert np.allclose([float(v) for v in row[2:5]], flat[i].pos, atol=1e-5)


def test_parts_list_counts():
    flat, _ = order_steps(house())
    assert sum(n for _, _, n in parts_list(flat)) == len(flat)


@pytest.mark.skipif(not lpub.available(), reason="LPub3D not installed")
def test_pdf_end_to_end(tmp_path):
    from brickagent import Assembly, move
    model = Assembly("tiny")  # a few parts keep the uncached run to about a minute
    model.add("plate 2x4", color="green")
    model.add("brick 2x2", pose=move(-20, -24, 0), color="red")
    model.add("brick 2x2", pose=move(-20, -48, 0), color="white")
    check(model)
    info = make_instructions(model, tmp_path, "Test Tiny", views=("home",))
    assert info["pdf"].exists() and info["cover"].exists()
    assert info["pages"] == len(PdfReader(str(info["pdf"])).pages)
    assert info["pages"] == 3  # cover, up to four steps, parts list


def test_hanging_part_waits_for_its_holder():
    from brickagent import Assembly, move
    model = Assembly("hang")
    model.add("brick 2x2", color="red")
    model.add("brick 2x2", pose=move(0, -24, 0), color="red")
    model.add("plate 2x4", pose=move(20, -32, 0), color="blue")
    model.add("brick 2x2", pose=move(40, -8, 0), color="white")  # hangs under the plate's overhang
    flat, steps = order_steps(model)
    order = [flat[i].color for s in steps for i in s.parts]
    assert order[-1] == order_steps(model)[0][3].color and len(order) == len(flat)


def test_parts_by_size_groups_colours():
    from brickagent import Assembly, move
    from brickmagination.instructions import parts_by_size
    model = Assembly("t")
    for x, color in ((0, "red"), (80, "red"), (160, "white")):
        model.add("brick 2x2", pose=move(x, 0, 0), color=color)
    [(name, _, colours)] = parts_by_size(order_steps(model)[0])
    assert name == "brick 2x2" and [n for _, n in colours] == [2, 1]


def test_rejects_unknown_steps_per_page(tmp_path):
    with pytest.raises(ValueError):
        make_instructions(house(), tmp_path, "t", steps_per_page=3)


def _fake_renders(monkeypatch):
    """Stand in for LPub3D so page layout is tested where it is not installed."""
    from PIL import Image
    from brickmagination import instructions

    def step_renders(flat, steps, *a):
        img = Image.new("RGB", (instructions.RENDER, instructions.RENDER), "white")
        img.paste((200, 0, 0), (400, 400, 1200, 1200))
        return [img] * len(steps), [None] * len(steps), 0.0

    monkeypatch.setattr(instructions, "_batch_step_renders", step_renders)
    monkeypatch.setattr(instructions, "_prime_thumbnails", lambda *a: 0.0)
    monkeypatch.setattr(instructions, "part_thumbnail", lambda *a: (Image.new("RGB", (80, 60), "red"), 0.0))
    return instructions


@pytest.mark.parametrize("per_page", [1, 2, 4, 6, 8])
def test_every_layout_pages_the_steps(monkeypatch, tmp_path, per_page):
    from PIL import Image
    instructions = _fake_renders(monkeypatch)
    flat, steps = order_steps(house())
    Image.new("RGB", (10, 10), "white").save(tmp_path / "c.png")
    instructions.build_booklet(flat, steps, "t", tmp_path / "c.png", tmp_path / "o.pdf", tmp_path, tmp_path,
                               angles=(30, 45), timeout=5, steps_per_page=per_page)
    parts_pages = 0

    def count_page():
        nonlocal parts_pages
        parts_pages += 1
        page = Image.new("RGB", (1240, 1754), "white")
        return page, instructions.ImageDraw.Draw(page)

    instructions._parts_pages(flat, lambda *a: Image.new("RGB", (80, 60)), count_page, (1240, 1754))
    assert len(PdfReader(str(tmp_path / "o.pdf")).pages) == 1 + -(-len(steps) // per_page) + parts_pages


def test_long_parts_list_runs_over_pages(monkeypatch):
    from PIL import Image
    from brickmagination import instructions
    blocks = [(f"part {n}", f"p{n}", [(1, 1), (4, 2)]) for n in range(30)]
    blocks.append(("tall", "tall", [(1, 1)] * 80))  # longer than one column
    monkeypatch.setattr(instructions, "parts_by_size", lambda flat: blocks)
    pages = []

    def new_page():
        pages.append(Image.new("RGB", (1240, 1754), "white"))
        return pages[-1], instructions.ImageDraw.Draw(pages[-1])

    instructions._parts_pages([], lambda *a: Image.new("RGB", (80, 60)), new_page, (1240, 1754))
    assert len(pages) >= 3


# ---------------------------------------------------------------- batched renders

def test_recolour_steps_colours_by_step_and_keeps_geometry():
    from brickmagination import lpub_batch
    text = "0 FILE m\n1 7 1 2 3 1 0 0 0 1 0 0 0 1 3001.dat\n0 STEP\n1 7 4 5 6 1 0 0 0 1 0 0 0 1 3001.dat\n0 STEP\n0 NOFILE\n"
    out = lpub_batch.recolour_steps(text).splitlines()
    assert [ln.split()[1] for ln in out if ln.startswith("1 ")] == ["4", "1"]
    assert out[1].split()[2:] == text.splitlines()[1].split()[2:]


def test_new_part_masks_find_changed_pixels(tmp_path):
    from PIL import Image
    from brickmagination import lpub_batch
    paths = []
    for n, box in enumerate([None, (2, 2, 6, 6)]):
        img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        if box:
            img.paste((255, 0, 0, 255), box)
        paths.append(tmp_path / f"{n}.png")
        img.save(paths[-1])
    masks = lpub_batch.new_part_masks(paths)
    assert masks[0] is None and masks[1].getbbox() == (2, 2, 6, 6)


def test_render_steps_rejects_wrong_picture_count(monkeypatch, tmp_path):
    from brickmagination import lpub_batch
    monkeypatch.setattr(lpub, "run", lambda args, **kw: (tmp_path / "s01.png").write_bytes(b"x"))
    with pytest.raises(lpub_batch.BatchError):
        lpub_batch.render_steps(tmp_path / "m.mpd", "s", 3, work=tmp_path, args=[], size=10)


def test_booklet_falls_back_when_batch_fails(monkeypatch, tmp_path):
    from brickmagination import instructions, lpub_batch
    called = []
    monkeypatch.setattr(instructions, "_batch_step_renders", lambda *a, **k: (_ for _ in ()).throw(lpub_batch.BatchError("x")))
    monkeypatch.setattr(instructions, "_single_step_renders", lambda *a, **k: called.append(1) or (_ for _ in ()).throw(StopIteration))
    model = house()
    flat, steps = order_steps(model)
    with pytest.raises(StopIteration):
        instructions.build_booklet(flat, steps, "t", tmp_path / "c.png", tmp_path / "o.pdf", tmp_path, tmp_path, angles=(30, 45), timeout=5)
    assert called


def test_no_fade_flags_remain():
    import inspect
    assert "fade_opacity" not in inspect.getsource(lpub) and '"--fade' not in inspect.getsource(lpub)
    assert "fade_opacity" not in inspect.signature(make_instructions).parameters


# ---------------------------------------------------------------- bags

def _drawn(monkeypatch, tmp_path, model, **kw):
    """Lay the booklet out with fake renders; (every text drawn, the PDF's steps, its flat part list)."""
    from PIL import Image
    instructions = _fake_renders(monkeypatch)
    texts, real = [], instructions.ImageDraw.ImageDraw.text

    def text(self, xy, s, *a, **k):
        texts.append(s)
        return real(self, xy, s, *a, **k)

    monkeypatch.setattr(instructions.ImageDraw.ImageDraw, "text", text)
    flat, steps = order_steps(model)
    Image.new("RGB", (10, 10), "white").save(tmp_path / "c.png")
    instructions.build_booklet(flat, steps, "t", tmp_path / "c.png", tmp_path / "o.pdf", tmp_path, tmp_path,
                               angles=(30, 45), timeout=5, **kw)
    return texts, steps, flat


def _bag_marks(texts):
    return [t for t in texts if "bag " in t]  # one per step, in step order


@pytest.mark.parametrize("per_page", [1, 8])
def test_bag_marks_on_each_step(monkeypatch, tmp_path, per_page):
    from brickmagination.order_build import bag_of_step
    texts, steps, _ = _drawn(monkeypatch, tmp_path, house(), bags=3, steps_per_page=per_page)
    bags = bag_of_step([len(s.parts) for s in steps], 3)
    assert _bag_marks(texts) == [f"Open\nbag {b}" if i == 0 or b != bags[i - 1] else f"bag {b}" for i, b in enumerate(bags)]
    assert [t for t in _bag_marks(texts) if t.startswith("Open")] == ["Open\nbag 1", "Open\nbag 2", "Open\nbag 3"]


def test_booklet_bags_agree_with_the_order_lists(monkeypatch, tmp_path):
    import runpy
    import shutil
    from collections import Counter
    from pathlib import Path

    from brickmagination.order_build import lines_from_run

    duck = Path(__file__).resolve().parents[1] / "examples" / "duck" / "build.py"
    shutil.copy(duck, tmp_path / "build.py")
    texts, steps, flat = _drawn(monkeypatch, tmp_path, runpy.run_path(str(duck))["build"](), bags=3)
    marks = _bag_marks(texts)
    assert len(marks) == len(steps)
    in_pdf = Counter((mark.split()[-1], flat[i].stem.lower(), flat[i].color) for mark, step in zip(marks, steps) for i in step.parts)
    ordered = {(x.group.split()[-1], x.part, x.colour): x.qty for x in lines_from_run(tmp_path, 3)}
    assert dict(in_pdf) == ordered


def test_one_bag_draws_no_marker(monkeypatch, tmp_path):
    texts, _, _ = _drawn(monkeypatch, tmp_path, house(), bags=1)
    assert not _bag_marks(texts)


@pytest.mark.parametrize("bags, note", [(1, ""), (3, "Built in 3 bags"), (500, "Built in {steps} bags")])
def test_cover_says_how_many_bags(monkeypatch, tmp_path, bags, note):
    from types import SimpleNamespace
    instructions = _fake_renders(monkeypatch)
    seen = {}

    def cover(title, views, rows, out, **kw):
        from PIL import Image
        seen.update(kw)
        Image.new("RGB", (10, 10), "white").save(out)

    monkeypatch.setattr(instructions, "compose_cover", cover)
    monkeypatch.setattr(lpub, "render_png", lambda *a, **k: SimpleNamespace(seconds=0.0))
    info = make_instructions(house(), tmp_path, "t", bags=bags)
    assert seen["note"] == note.format(steps=info["steps"])


@pytest.mark.parametrize("pieces, bags", [(200, 1), (201, 2)])
def test_bags_by_default_over_200_pieces(monkeypatch, tmp_path, pieces, bags):
    from types import SimpleNamespace

    from brickagent import Assembly, move
    model = Assembly("row")
    for i in range(pieces):
        model.add("brick 2x2", pose=move(40 * (i % 20), 0, 40 * (i // 20)), color="red")
    instructions = _fake_renders(monkeypatch)
    seen = {}
    monkeypatch.setattr(instructions, "build_booklet",
                        lambda *a, **k: seen.update(k) or {"steps": [], "parts": 0.0, "total_pages": 1})
    monkeypatch.setattr(instructions, "compose_cover", lambda *a, **k: None)
    monkeypatch.setattr(lpub, "render_png", lambda *a, **k: SimpleNamespace(seconds=0.0))
    make_instructions(model, tmp_path, "t")
    assert seen["bags"] == bags

def test_rejects_bags_below_one(tmp_path):
    with pytest.raises(ValueError, match="at least 1"):
        make_instructions(house(), tmp_path, "t", bags=0)


@pytest.mark.parametrize("divide", [1, 3])
def test_automatic_bags_agree_with_the_order_lists(monkeypatch, tmp_path, capsys, divide):
    """The same small model, nobody saying how many bags: the booklet and the order lists pick the same count and split."""
    import runpy
    import shutil
    from collections import Counter
    from pathlib import Path
    from types import SimpleNamespace

    from brickmagination.order_build import lines_from_run

    monkeypatch.delenv("BRICKMAGINATION_LOG_LEVEL", raising=False)
    duck = Path(__file__).resolve().parents[1] / "examples" / "duck" / "build.py"
    shutil.copy(duck, tmp_path / "build.py")
    model = runpy.run_path(str(duck))["build"]()
    model.write(tmp_path / "model.mpd")
    flat, steps = order_steps(model)
    size = len(flat) // divide
    instructions = _fake_renders(monkeypatch)
    seen = {}

    def booklet(flat, steps, *a, bags, **kw):
        seen["bags"] = bags
        return {"steps": [], "parts": 0.0, "total_pages": 1}

    def cover(title, views, rows, out, **kw):
        seen["note"] = kw["note"]

    monkeypatch.setattr(instructions, "build_booklet", booklet)
    monkeypatch.setattr(instructions, "compose_cover", cover)
    monkeypatch.setattr(lpub, "render_png", lambda *a, **k: SimpleNamespace(seconds=0.0))
    make_instructions(model, tmp_path, "t", bag_pieces=size)
    said = capsys.readouterr().err
    lines = lines_from_run(tmp_path, None, bag_pieces=size)
    bags = seen["bags"]
    if divide == 1:  # one bag: no cover line, nothing said, as with --bags 1
        assert bags == 1 and seen["note"] == "" and "bag" not in said and {x.group for x in lines} == {""}
        return
    assert bags > 1 and seen["note"] == f"Built in {bags} bags" and f"{bags} bags (automatic, about " in said
    bag_of = bag_of_step([len(s.parts) for s in steps], bags)
    in_pdf = Counter((f"bag {b}", flat[i].stem.lower(), flat[i].color) for b, step in zip(bag_of, steps) for i in step.parts)
    assert dict(in_pdf) == {(x.group, x.part, x.colour): x.qty for x in lines}


# ---------------------------------------------------------------- compact steps


def _bricks(spots):
    from brickagent import Assembly, move
    model = Assembly("spots")
    for x, z in spots:  # in studs
        model.add("brick 2x2", pose=move(20 * x, 0, 20 * z), color="red")
    return model


def _spread(flat, step):
    """The longest side, in studs, of the area one step's parts cover."""
    box = np.array([_bounds(flat[i]) for i in step.parts])
    return float(np.max(box[:, 1].max(0)[[0, 2]] - box[:, 0].min(0)[[0, 2]])) / 20


def test_distant_groups_on_one_layer_are_separate_steps():
    flat, steps = order_steps(_bricks([(0, 0), (2, 0), (40, 0), (42, 0)]))
    assert [sorted(s.parts) for s in steps] == [[0, 1], [2, 3]]


def test_a_compact_layer_stays_one_step():
    flat, steps = order_steps(_bricks([(0, 0), (2, 0), (0, 2), (2, 2), (6, 0)]))
    assert [sorted(s.parts) for s in steps] == [[0, 1, 2, 3, 4]]


def test_a_long_wall_is_built_from_one_end_to_the_other():
    flat, steps = order_steps(_bricks([(x, 0) for x in range(0, 60, 2)]))
    assert all(_spread(flat, s) <= 16 and len(s.parts) <= 8 for s in steps)
    middles = [np.mean([flat[i].pos[0] for i in s.parts]) for s in steps]
    assert middles == sorted(middles)


def test_no_flood_of_single_part_steps():
    flat, steps = order_steps(_bricks([(x, z) for x in range(0, 40, 4) for z in (0, 4)]))
    assert min(len(s.parts) for s in steps) > 1


def test_small_far_layer_does_not_join_the_previous_step():
    from brickagent import Assembly, move
    model = _bricks([(0, 0), (40, 0)])
    model.add("brick 2x2", pose=move(0, -24, 0), color="blue")
    flat, steps = order_steps(model)
    assert all(_spread(flat, s) <= 16 for s in steps)


def test_step_order_is_deterministic():
    model = _bricks([(x, z) for x in range(0, 30, 2) for z in (0, 10)])
    assert order_steps(model)[1] == order_steps(model)[1]
