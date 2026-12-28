"""Close-up framing of step pictures: the region and crop arithmetic, the booklet's use of it and the --zoom option. Offline."""

import numpy as np
import pytest
from PIL import Image

from brickmagination import booklet, cli, framing, instructions, skill
from brickmagination.samples import house

PPU = 1.0
INK = (100, 100, 1500, 1100)  # the drawn part of a wide model in a 1600 render
AREA = (540, 500)  # room for two pictures on the page
WHOLE = 0.19  # the scale whole-model pictures get


def _points(left, top, right, bottom):
    return np.array([(left, top), (right, bottom)], float)


def _contains(window, points):
    return (window[0] <= points[:, 0].min() and window[1] <= points[:, 1].min()
            and window[2] >= points[:, 0].max() and window[3] >= points[:, 1].max())


def test_region_has_context_and_a_minimum_size():
    one = framing.region(_points(700, 500, 720, 520), INK, PPU)  # a single small brick
    assert one[2] - one[0] >= framing.MIN_SPAN_LDU and one[3] - one[1] >= framing.MIN_SPAN_LDU
    wide = framing.region(_points(400, 500, 900, 520), INK, PPU)
    assert wide[0] == 400 - framing.CONTEXT * 500 and wide[2] == 900 + framing.CONTEXT * 500


def test_region_stays_on_what_is_drawn():
    assert framing.region(_points(110, 110, 130, 130), INK, PPU)[:2] == INK[:2]
    assert framing.region(_points(5000, 5000, 5100, 5100), INK, PPU) is None


def test_close_up_holds_the_new_parts_and_shares_one_scale():
    new = [_points(300, 300, 360, 340), _points(1200, 340, 1290, 400)]  # front and back see them at mirrored places
    regions = [framing.region(p, INK, PPU) for p in new]
    scale, side_by_side, windows = framing.frame(regions, [INK, INK], AREA, WHOLE)
    sizes = [(w[2] - w[0], w[3] - w[1]) for w in windows]
    assert sizes[0] == sizes[1]
    assert all(_contains(w, p) for w, p in zip(windows, new))
    width, height = (s * scale for s in sizes[0])
    assert (2 * width if side_by_side else width) <= AREA[0] + 2 and (height if side_by_side else 2 * height) <= AREA[1] + 2


def test_magnification_is_limited():
    regions = [framing.region(_points(700, 500, 705, 505), INK, 0.1)] * 2
    scale, _, _ = framing.frame(regions, [INK, INK], AREA, WHOLE)
    assert scale == pytest.approx(WHOLE * framing.MAX_GAIN)


def test_never_blown_up_past_the_render():
    regions = [framing.region(_points(700, 500, 705, 505), INK, 0.1)] * 2
    scale, _, _ = framing.frame(regions, [INK, INK], (2400, 2400), 0.6)
    assert scale == framing.MAX_UPSCALE


@pytest.mark.parametrize("new", [_points(150, 150, 1450, 1050),  # parts all over the model
                                 _points(300, 300, 1100, 800)])  # a gain under MIN_GAIN
def test_whole_model_when_a_close_up_gains_little(new):
    assert framing.frame([framing.region(new, INK, PPU)] * 2, [INK, INK], AREA, 0.3) is None


def test_whole_model_when_a_view_has_no_region():
    assert framing.frame([None, framing.region(_points(700, 500, 720, 520), INK, PPU)], [INK, INK], AREA, WHOLE) is None


def test_projection_centres_the_target_with_up_upwards():
    flat, _ = instructions.order_steps(house())
    camera = instructions.camera_position(flat)
    centre, above = framing.project(np.array([camera[1], camera[1] + (0, -40, 0)]), camera, 30, 1600)
    assert np.allclose(centre, 800) and above[1] < 800 and above[0] == pytest.approx(800)


# ---------------------------------------------------------------- the booklet


def _wide_row():
    from brickagent import Assembly, move
    model = Assembly("row")
    for i in range(240):  # 40 studs by 24
        model.add("brick 2x2", pose=move(40 * (i % 20), 0, 40 * (i // 20)), color="red")
    return model


def _layout(monkeypatch, tmp_path, **kw):
    """Lay the booklet out on stand-in renders (the whole model's outline); returns the page pictures and close-up count."""
    def renders(flat, steps, title, camera, work, timeout):
        img = Image.new("RGB", (instructions.RENDER,) * 2, "white")
        img.paste((200, 0, 0), (150, 450, 1450, 1150))
        return [img] * len(steps), [None] * len(steps), 0.0

    closes, frame = [], framing.frame

    def counting(*a, **k):
        result = frame(*a, **k)
        closes.append(result)
        return result

    pages = []
    monkeypatch.setattr(instructions, "_batch_step_renders", renders)
    monkeypatch.setattr(instructions, "_prime_thumbnails", lambda *a: 0.0)
    monkeypatch.setattr(instructions, "part_thumbnail", lambda *a: (Image.new("RGB", (80, 60), "red"), 0.0))
    monkeypatch.setattr(framing, "frame", counting)
    monkeypatch.setattr(Image.Image, "save", lambda self, path, *a, **k: pages.extend([self, *k.get("append_images", [])]))
    flat, steps = instructions.order_steps(_wide_row())
    cover = tmp_path / "c.png"
    with monkeypatch.context() as m:
        m.setattr(Image, "open", lambda *a, **k: Image.new("RGB", (10, 10), "white"))
        instructions.build_booklet(flat, steps, "t", cover, tmp_path / "o.pdf", tmp_path, tmp_path, angles=(30, 45),
                                   timeout=5, steps_per_page=6, **kw)
    return pages, closes


def test_booklet_zooms_by_default(monkeypatch, tmp_path):
    pages, closes = _layout(monkeypatch, tmp_path)
    assert any(c is not None for c in closes)
    for scale, _, windows in filter(None, closes):
        assert len({(w[2] - w[0], w[3] - w[1]) for w in windows}) == 1


def test_zoom_off_frames_nothing(monkeypatch, tmp_path):
    auto, _ = _layout(monkeypatch, tmp_path)
    with monkeypatch.context() as m:
        m.setattr(framing, "region", lambda *a: pytest.fail("zoom off must not look for a region"))
        off, closes = _layout(m, tmp_path, zoom="off")
    assert closes == []
    assert any(a.tobytes() != b.tobytes() for a, b in zip(auto, off))


def test_unknown_zoom_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="zoom"):
        instructions.make_instructions(house(), tmp_path, "t", zoom="big")


# ---------------------------------------------------------------- the option


@pytest.mark.parametrize("extra, zoom", [([], "auto"), (["--zoom", "off"], "off")])
def test_commands_pass_zoom_on(monkeypatch, tmp_path, extra, zoom):
    seen = []
    monkeypatch.setattr(booklet, "make_booklet", lambda *a, **k: seen.append(k["zoom"]) or {})
    assert cli.main(["instructions", str(tmp_path), *extra]) == 0
    monkeypatch.setattr(skill, "_run_dir", lambda d: tmp_path)
    assert skill.main(["instructions", str(tmp_path), *extra]) == 0
    assert seen == [zoom, zoom]


def test_commands_reject_other_zoom_values(capsys):
    for run in (cli.main, skill.main):
        with pytest.raises(SystemExit):
            run(["instructions", "x", "--zoom", "big"])
    assert "invalid choice" in capsys.readouterr().err


def test_make_booklet_hands_zoom_to_its_runner(monkeypatch, tmp_path):
    (tmp_path / "build.py").write_text("def build():\n    pass\n")
    seen = {}

    def stop(cmd, **kw):
        seen["cmd"] = cmd
        raise KeyboardInterrupt

    monkeypatch.setattr(booklet, "_run_streaming", stop)
    monkeypatch.setattr("brickmagination.guard.check_file", lambda p: None)
    with pytest.raises(KeyboardInterrupt):
        booklet.make_booklet(tmp_path, title="t", zoom="off")
    assert seen["cmd"][-3] == "off"
