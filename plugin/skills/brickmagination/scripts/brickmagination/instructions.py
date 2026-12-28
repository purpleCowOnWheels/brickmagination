"""Turn a checked model into an instruction PDF: step order, LDraw with fixed camera, LPub3D render, cover page."""

import json
import math
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from importlib.resources import files
from itertools import product
from pathlib import Path

import brickagent
import numpy as np
from brickagent import Placed, catalog
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps
from pypdf import PdfReader, PdfWriter

from . import framing, lpub, lpub_batch
from .progress import say, seconds
from .layouts import DEFAULT_STEPS_PER_PAGE, DEFAULT_ZOOM, LAYOUTS, ZOOMS
from .order_build import DEFAULT_BAG_PIECES, auto_bags, bag_of_step, describe_bags

RENDER = 1600  # side of the square step renders in pixels
DEFAULT_CAP = 8
CAPTION = 28  # height of the "back" caption under a step's pictures
EPS = 0.5  # LDU tolerance when comparing heights
LINK = 80  # LDU: parts with a wider gap than this (4 studs) on the table plan never share a step
SPREAD = 320  # LDU: how far one step may reach along x or z (16 studs), or SPREAD_PARTS times its longest part
SPREAD_PARTS = 2
NEARBY = 240  # LDU: parts that all fit within this (12 studs) are one area whatever the gaps between them


# ---------------------------------------------------------------- step ordering

@dataclass(frozen=True)
class Step:
    parts: tuple[int, ...]  # indices into the flat part list, in placement order
    layer: int  # which height layer this step belongs to (0 = lowest)


def _bounds(p: Placed) -> np.ndarray:
    box = np.array([p.pose(c) for c in product(*zip(*catalog.measure(p.stem)))])
    return np.stack((box.min(0), box.max(0)))  # (lo, hi); +y is down, so hi[1] is the bottom of the part


def _gap(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between two parts on the table plan; `a` and `b` are ((x, z) low, (x, z) high) footprints."""
    return float(np.hypot(*np.maximum(np.maximum(a[0] - b[1], b[0] - a[1]), 0)))


def _extent(group: list[int], foot: np.ndarray) -> float:
    """How far the parts reach along x or z, whichever is further."""
    return float((foot[group, 1].max(0) - foot[group, 0].min(0)).max())


def _compact(group: list[int], foot: np.ndarray) -> bool:
    """Whether the parts reach no further than one step may."""
    longest = float((foot[group, 1] - foot[group, 0]).max())
    return _extent(group, foot) <= max(SPREAD, SPREAD_PARTS * longest) + EPS


def _together(a: list[int], b: list[int], foot: np.ndarray) -> bool:
    """Whether two groups are close enough to be one step."""
    return _extent(a + b, foot) <= NEARBY + EPS or (_near(a, b, foot) <= LINK and _compact(a + b, foot))


def _clusters(parts: list[int], foot: np.ndarray) -> list[list[int]]:
    """`parts` in sets that no gap wider than LINK runs through."""
    left, out = list(parts), []
    while left:
        found = [left.pop(0)]
        for i in found:  # grows while it is walked
            near = [j for j in left if _gap(foot[i], foot[j]) <= LINK]
            found += near
            left = [j for j in left if j not in near]
        out.append(found)
    return out


def _areas(parts: list[int], foot: np.ndarray, cap: int) -> list[list[int]]:
    """Split one layer's parts into steps that each cover one small area, at most `cap` parts in each.

    Separate clusters are split apart first; a cluster that is too big or reaches too far is cut across its longer side.
    """
    if len(parts) <= cap and _extent(parts, foot) <= NEARBY + EPS:
        return [parts]
    found = _clusters(parts, foot)
    if len(found) > 1:
        return [g for c in found for g in _areas(c, foot, cap)]
    n = len(parts)
    if n <= cap and _compact(parts, foot):
        return [parts]
    centre = foot.mean(1)
    span = centre[parts].max(0) - centre[parts].min(0)
    axis = int(span[1] > span[0])
    line = sorted(parts, key=lambda i: (centre[i][axis], centre[i][1 - axis], i))
    pieces = max(-(-n // cap), 2)
    cut = round(n * (pieces // 2) / pieces)
    return _areas(line[:cut], foot, cap) + _areas(line[cut:], foot, cap)


def _near(a: list[int], b: list[int], foot: np.ndarray) -> float:
    return min(_gap(foot[i], foot[j]) for i in a for j in b)


def _join_small(groups: list[list[int]], foot: np.ndarray, cap: int) -> list[list[int]]:
    """Merge a group of under half `cap` into its nearest neighbour where the two still make one compact step."""
    groups = list(groups)
    while True:
        pairs = [(_near(a, b, foot), i, j) for i, a in enumerate(groups) for j, b in enumerate(groups)
                 if i < j and min(len(a), len(b)) < cap / 2 and len(a) + len(b) <= cap and _together(a, b, foot)]
        best = min(pairs, default=None)
        if best is None:
            return groups
        _, i, j = best
        groups[i] += groups.pop(j)


def _walk(groups: list[list[int]], foot: np.ndarray, after: list[int]) -> list[list[int]]:
    """Order the steps so each is the nearest one left to the step before it (`after` for the first)."""
    left, out = list(groups), []
    while left:
        if after:
            here = foot[after].mean((0, 1))
            best = min(range(len(left)), key=lambda k: (_near(left[k], after, foot),
                                                        float(np.hypot(*(foot[left[k]].mean((0, 1)) - here))), k))
        else:  # start in one corner
            best = min(range(len(left)), key=lambda k: (*foot[left[k]].mean((0, 1))[::-1], k))
        after = left.pop(best)
        out.append(after)
    return out


def order_steps(model, cap: int = DEFAULT_CAP) -> tuple[tuple[Placed, ...], list[Step]]:
    """Group the parts of `model` (an Assembly) into build steps, lowest first.

    A part is only added once it stands on the table or connects to a part from an earlier step, so nothing is placed
    in mid-air: a part that hangs is clipped on from underneath after its holder. Layers are never mixed in one step.
    Within a layer, each step is one compact area of at most `cap` parts (see _areas), and the next step is the nearest
    one left, so building moves from an area to its neighbour.
    """
    flat = brickagent.parts(model)
    box = [_bounds(p) for p in flat]
    bottom = np.array([b[1][1] for b in box])
    foot = np.array([b[:, [0, 2]] for b in box])  # (low, high) x and z of each part

    # layer index from bottom height, rounded to the tolerance; larger y is lower
    keys = sorted({round(float(v) / EPS) for v in bottom}, reverse=True)
    layer_of = [keys.index(round(float(v) / EPS)) for v in bottom]

    touching = [set() for _ in flat]  # parts joined to each part by a connection
    for e in brickagent.connections(model).edges:
        touching[int(e["a"])].add(int(e["b"]))
        touching[int(e["b"])].add(int(e["a"]))

    steps: list[Step] = []
    placed: set[int] = set()
    waiting = set(range(len(flat)))
    while waiting:
        # only parts that stand on the table or join something already built; a part hung from above waits for its holder
        ready = [i for i in waiting if layer_of[i] == 0 or touching[i] & placed]
        ready = ready or list(waiting)  # nothing joins (a disconnected model): carry on from the lowest part
        layer = min(layer_of[i] for i in ready)
        left = sorted(i for i in ready if layer_of[i] == layer)
        waiting.difference_update(left)
        placed.update(left)
        last = list(steps[-1].parts) if steps else []
        groups = _walk(_join_small(_areas(left, foot, cap), foot, cap), foot, last)
        # a layer of one or two parts joins the previous step when it is close by and nothing in it connects to that step
        if len(groups) == 1 and len(groups[0]) <= 2 and steps:
            if (len(last) + len(groups[0]) <= cap and not any(touching[i] & set(last) for i in groups[0])
                    and _together(last, groups[0], foot)):
                steps[-1] = Step((*last, *groups[0]), layer)
                continue
        steps.extend(Step(tuple(g), layer) for g in groups)
    return flat, steps


# ---------------------------------------------------------------- LDraw emit

def emit_mpd(flat: tuple[Placed, ...], steps: list[Step], title: str, *, angles=(30, 45), scale: float | None = None,
             with_steps: bool = True) -> str:
    """MPD text with `0 STEP` between steps and a fixed camera so every page shares one angle and scale."""
    lines = ["0 FILE model.ldr", f"0 {title}", "0 Name: model.ldr", f"0 !LPUB ASSEM CAMERA_ANGLES GLOBAL {angles[0]} {angles[1]}"]
    if scale:
        lines.append(f"0 !LPUB ASSEM MODEL_SCALE GLOBAL {scale}")
    for step in steps:
        for i in step.parts:
            p = flat[i]
            nums = [f"{v:.6f}".rstrip("0").rstrip(".") or "0" for v in (*p.pos, *p.rot)]
            lines.append(f"1 {p.color} {' '.join('0' if n == '-0' else n for n in nums)} {p.stem}.dat")
        if with_steps:
            lines.append("0 STEP")
    return "\n".join(lines) + "\n0 NOFILE\n"


def count_parts(mpd_text: str) -> int:
    return sum(1 for line in mpd_text.splitlines() if line.startswith("1 "))


def count_steps(mpd_text: str) -> int:
    return sum(1 for line in mpd_text.splitlines() if line.strip() == "0 STEP")


# ---------------------------------------------------------------- cover page

_COLORS = json.loads((files("brickagent") / "_data" / "v1" / "colors.json").read_text())["colors"]
_BY_CODE = {c["code"]: c for c in _COLORS}


def colour_name(code: int) -> str:
    return _BY_CODE.get(code, {}).get("name", str(code)).replace("_", " ").title()


def colour_hex(code: int) -> str:
    return _BY_CODE.get(code, {}).get("hex", "#CCCCCC")


def parts_list(flat) -> list[tuple[str, int, int]]:
    """(part name, colour code, count), most numerous first."""
    counts = Counter((p.stem, p.color) for p in flat)
    rows = [(brickagent.name(stem), color, n) for (stem, color), n in counts.items()]
    return sorted(rows, key=lambda r: (-r[2], r[0], r[1]))


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size, index=1 if bold and path.endswith(".ttc") else 0)
            except OSError:
                continue
    return ImageFont.load_default(size)


def _fit(path: Path, box: int) -> Image.Image:
    """Load a render, flatten onto white, crop to the model, and scale to fit a square `box`."""
    img = Image.open(path).convert("RGBA")
    flat = Image.new("RGB", img.size, "white")
    flat.paste(img, mask=img.split()[3])
    diff = ImageChops.difference(flat, Image.new("RGB", flat.size, "white")).getbbox()
    if diff:
        pad = 12
        flat = flat.crop((max(diff[0] - pad, 0), max(diff[1] - pad, 0), min(diff[2] + pad, flat.width),
                          min(diff[3] + pad, flat.height)))
    flat.thumbnail((box, box))
    return flat


def compose_cover(title: str, views: dict[str, Path], rows: list[tuple[str, int, int]], out: Path, *,
                  reference: Path | None = None, size: tuple[int, int] = (1240, 1754), note: str = "") -> Path:
    """Cover page: title, hero view beside the reference image (if any), two more angles, then the parts list."""
    W, H = size
    page = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(page)

    def centred(text: str, y: int, font, fill="#1a1a1a", cx: int = W // 2):
        w = draw.textlength(text, font=font)
        draw.text((cx - w / 2, y), text, font=font, fill=fill)

    centred(title, int(H * 0.03), _font(64, bold=True))
    if note:
        centred(note, int(H * 0.03) + 82, _font(28), "#555555")
    names = list(views)
    hero, others = names[0], names[1:]

    top = int(H * 0.11)
    hero_box = int(W * (0.44 if reference else 0.66))
    if reference:
        for cx, img, caption in ((W * 0.27, _fit(reference, hero_box), "Reference"),
                                 (W * 0.73, _fit(views[hero], hero_box), "Model")):
            page.paste(img, (int(cx - img.width / 2), top + (hero_box - img.height) // 2))
            centred(caption, top + hero_box + 6, _font(28), "#555555", int(cx))
    else:
        img = _fit(views[hero], hero_box)
        page.paste(img, ((W - img.width) // 2, top + (hero_box - img.height) // 2))

    small = int(W * 0.3)
    row = top + hero_box + 56
    if others:
        gap = W // (len(others) + 1)
        for k, name in enumerate(others, 1):
            img = _fit(views[name], small)
            page.paste(img, (gap * k - img.width // 2, row + (small - img.height) // 2))
            centred(name.title(), row + small + 4, _font(26), "#555555", gap * k)

    y = row + small + 64
    centred("Parts", y, _font(40, bold=True))
    y += 64
    font, line = _font(26), 40
    room = (H - y - 40) // line
    columns = 1 if len(rows) <= room else 2
    per = -(-len(rows) // columns)
    colw = (W - 160) // columns
    for k, (name, code, n) in enumerate(rows):
        x = 80 + (k // per) * colw
        yy = y + (k % per) * line
        draw.rectangle((x, yy + 4, x + 28, yy + 32), fill=colour_hex(code), outline="#333333")
        label = f"{n} x  {name}  ({colour_name(code)})"
        while draw.textlength(label, font=font) > colw - 60 and len(name) > 12:  # keep within its column
            name = name[:-4].rstrip() + "..." if not name.endswith("...") else name[:-7].rstrip() + "..."
            label = f"{n} x  {name}  ({colour_name(code)})"
        draw.text((x + 44, yy), label, font=font, fill="#1a1a1a")
    out.parent.mkdir(parents=True, exist_ok=True)
    page.save(out)
    return out


def prepend_cover(cover_png: Path, pdf: Path) -> int:
    """Put the cover image in front of the instruction pages, in place. Returns the page count."""
    reader = PdfReader(str(pdf))
    first = reader.pages[0].mediabox if reader.pages else None
    cover_pdf = cover_png.with_suffix(".pdf")
    Image.open(cover_png).save(cover_pdf, "PDF", resolution=150)
    writer = PdfWriter()
    cover_page = writer.add_page(PdfReader(str(cover_pdf)).pages[0])
    if first is not None:  # scale the cover to the instruction page size
        w, h = float(first.width), float(first.height)
        cw, ch = float(cover_page.mediabox.width), float(cover_page.mediabox.height)
        cover_page.scale_by(min(w / cw, h / ch))
    for page in reader.pages:
        writer.add_page(page)
    tmp = pdf.with_suffix(".tmp.pdf")
    with open(tmp, "wb") as f:
        writer.write(f)
    tmp.replace(pdf)
    cover_pdf.unlink(missing_ok=True)
    return len(writer.pages)


# ---------------------------------------------------------------- own booklet (default backend)

FOV = 30


def camera_position(flat, angles=(30, 45), fov: float = FOV) -> tuple[np.ndarray, np.ndarray]:
    """(position, target) of the one camera that frames the whole finished model."""
    box = np.array([_bounds(p) for p in flat])
    lo, hi = box[:, 0].min(0), box[:, 1].max(0)
    centre, radius = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2
    lat, lon = (math.radians(a) for a in angles)
    direction = np.array([math.cos(lat) * math.sin(lon), -math.sin(lat), math.cos(lat) * math.cos(lon)])
    return centre + direction * radius / math.sin(math.radians(fov / 2)) * 1.05, centre


def fixed_camera(flat, angles=(30, 45), fov: float = FOV) -> list[str]:
    """LPub3D arguments for that camera, used for every step."""
    pos, centre = camera_position(flat, angles, fov)
    nums = [*pos, *centre, 0, -1, 0]
    return ["--fov", str(fov), "--camera-position-ldraw", *[f"{v:.1f}" for v in nums]]


def _flatten(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGBA")
    out = Image.new("RGB", img.size, "white")
    out.paste(img, mask=img.split()[3])
    return out


def _ink_box(img: Image.Image):
    return ImageChops.difference(img, Image.new("RGB", img.size, "white")).getbbox()


def fade_old(render: Image.Image, new_only: Image.Image | None, *, fade: float = 0.58) -> Image.Image:
    """Keep this step's new parts in full colour and wash everything else toward white, with a thin outline.

    `new_only` is a render of just the new parts at the same fixed camera, so its opaque pixels are exactly the
    new parts (a plain diff against the last step misses white bricks on a white wall).
    """
    if new_only is None:
        return render
    mask = new_only.split()[3].point(lambda v: 255 if v > 8 else 0).filter(ImageFilter.MaxFilter(3))
    washed = Image.blend(render, Image.new("RGB", render.size, "white"), fade)
    out = Image.composite(render, washed, mask)
    edge = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(5)), mask)
    return Image.composite(Image.new("RGB", render.size, "#222222"), out, edge.point(lambda v: 255 if v > 0 else 0))


def part_thumbnail(stem: str, color: int, cache: Path, work: Path, timeout: float) -> tuple[Image.Image, float]:
    """A small render of one part in its colour, cached on disk per part and colour. Returns (image, seconds)."""
    png = cache / f"{stem}_{color}.png"
    seconds = 0.0
    if not png.exists():
        say("instructions", f"part {stem} (colour {colour_name(color)}) was not in the batch: rendering it alone...", "debug")
        cache.mkdir(parents=True, exist_ok=True)
        one = work / f"part_{stem}_{color}.mpd"
        one.write_text(f"0 FILE p.ldr\n0 p\n1 {color} 0 0 0 1 0 0 0 1 0 0 0 1 {stem}.dat\n0 NOFILE\n")
        raw = work / f"part_{stem}_{color}.png"
        seconds = lpub.render_png(one, raw, viewpoint="home", size=400, work=work, timeout=timeout).seconds
        img = _flatten(raw)
        box = _ink_box(img)
        img.crop(box).save(png)
    return Image.open(png).convert("RGB"), seconds


def _batch_step_renders(flat, steps, title, camera, work: Path, timeout: float):
    """Two launches for the whole booklet: the cumulative model per step, and the same model with every step in its
    own colour, whose change from one step to the next marks the new parts. Returns (renders, masks, seconds)."""
    n = len(steps)
    text = emit_mpd(flat, steps, title)
    cum = work / "steps_cum.mpd"
    cum.write_text(text)
    coded = work / "steps_coded.mpd"
    coded.write_text(lpub_batch.recolour_steps(text))
    t0 = time.perf_counter()
    pngs = lpub_batch.render_steps(cum, "cum", n, work=work, args=camera, size=RENDER, timeout=timeout)
    coded_pngs = lpub_batch.render_steps(coded, "coded", n, work=work, args=camera, size=RENDER, timeout=timeout)
    seconds = time.perf_counter() - t0
    renders = [_flatten(p) for p in pngs]
    masks = lpub_batch.new_part_masks(coded_pngs)
    news = [None if m is None else _mask_image(m) for m in masks]
    return renders, news, seconds


def _mask_image(mask: Image.Image) -> Image.Image:
    """The mask as an RGBA picture whose alpha is the mask, the shape fade_old reads."""
    img = Image.new("RGBA", mask.size, (0, 0, 0, 0))
    img.putalpha(mask)
    return img


def _single_step_renders(flat, steps, title, camera, work: Path, timeout: float):
    """One launch per picture: the model up to each step, and each step's parts alone."""
    renders, news, seconds = [], [], []
    for n, step in enumerate(steps, 1):
        say("instructions", f"  step picture {n}/{len(steps)}...")
        mpd = work / f"step_{n}.mpd"
        mpd.write_text(emit_mpd(flat, steps[:n], title, with_steps=False))
        png = work / f"step_{n}.png"
        r = lpub.run(["--liblego", "-i", str(png), "-w", str(RENDER), "-h", str(RENDER), *camera, str(mpd)], cwd=work,
                     expect=png, timeout=timeout)
        seconds.append(r.seconds)
        renders.append(_flatten(png))
        if n == 1:  # everything is new on the first page
            news.append(None)
            continue
        only = work / f"new_{n}.mpd"
        only.write_text(emit_mpd(flat, [step], title, with_steps=False))
        onlypng = work / f"new_{n}.png"
        seconds[-1] += lpub.run(["--liblego", "-i", str(onlypng), "-w", str(RENDER), "-h", str(RENDER), *camera,
                                 str(only)], cwd=work, expect=onlypng, timeout=timeout).seconds
        news.append(Image.open(onlypng).convert("RGBA"))
    return renders, news, seconds


def _prime_thumbnails(flat, steps, cache: Path, work: Path, timeout: float) -> float:
    """Fill the part cache for every (part, colour) the booklet needs, in a few sheet launches. Seconds spent.

    Anything the sheet cannot produce is left for part_thumbnail to render one at a time."""
    need = sorted({(flat[i].stem, flat[i].color) for step in steps for i in step.parts})
    todo = [(s, c) for s, c in need if not (cache / f"{s}_{c}.png").exists()]
    if not todo:
        say("instructions", f"part pictures: all {len(need)} already cached")
        return 0.0
    say("instructions", f"rendering {len(todo)} part picture(s) for the parts lists ({len(need) - len(todo)} cached)...")
    t0 = time.perf_counter()
    try:
        items = [(s, c, tuple(np.array(v, float) for v in catalog.measure(s))) for s, c in todo]
        sheet = lpub_batch.thumbnail_sheet(items, work=work, timeout=timeout)
    except (lpub_batch.BatchError, OSError, KeyError, ValueError) as e:
        say("instructions", f"batch part pictures failed ({e}); rendering parts one at a time", "warning")
        return time.perf_counter() - t0
    missing = len(todo) - len(sheet)
    if missing:
        say("instructions", f"the batch made {len(sheet)} of {len(todo)} part pictures; the other {missing} are rendered "
                            "one at a time while the pages are laid out (a few seconds each)", "warning")
    cache.mkdir(parents=True, exist_ok=True)
    for (s, c), img in sheet.items():
        white = Image.new("RGB", img.size, "white")
        white.paste(img, mask=img.split()[3])
        white.save(cache / f"{s}_{c}.png")
    return time.perf_counter() - t0


def build_booklet(flat, steps, title: str, cover_png: Path, pdf: Path, out: Path, work: Path, *, angles, timeout: float,
                  size=(1240, 1754), steps_per_page: int = DEFAULT_STEPS_PER_PAGE, bags: int = 1,
                  zoom: str = DEFAULT_ZOOM) -> dict:
    """Render each step through LPub3D's fast image path with one fixed camera and compose the pages ourselves.

    Every step is drawn twice, from the front corner and from the opposite back corner, so parts on the far side show.
    Parts from earlier steps are washed toward white; the parts added in this step keep their true colour.
    `steps_per_page` picks the grid (see LAYOUTS); a parts-by-colour inventory closes the booklet.
    With `bags` > 1 each step shows its bag, split as `order --run --bags` splits the parts.
    With `zoom` "auto" a step whose new parts are a small area of a big model shows a close-up of that area (see
    framing); "off" always shows the whole model.
    """
    bag_of = bag_of_step([len(step.parts) for step in steps], bags)
    W, H = size
    timings = {"steps": [], "batched": True}
    views = []  # one (renders, new-part masks, crop box) per camera: the usual corner, then the opposite one
    looks = []  # per camera, for close-ups: (camera, drawn box of each step's picture)
    for name, view_angles in (("front", angles), ("back", (angles[0], angles[1] + 180))):
        camera = fixed_camera(flat, view_angles)
        folder = work / name
        folder.mkdir(parents=True, exist_ok=True)
        say("instructions", f"rendering {len(steps)} step pictures from the {name} in one LPub3D batch...")
        t0 = time.perf_counter()
        try:
            renders, news, batch_seconds = _batch_step_renders(flat, steps, title, camera, folder, timeout)
            timings["steps"].append(batch_seconds)
            say("instructions", f"step pictures done in {seconds(time.perf_counter() - t0)}")
        except (lpub_batch.BatchError, OSError) as e:  # wrong picture count or a failed launch: one picture at a time
            say("instructions", f"batch step render failed ({e}); falling back to one LPub3D launch per picture", "warning")
            renders, news, single = _single_step_renders(flat, steps, title, camera, folder, timeout)
            timings["steps"] += single
            timings["batched"] = False
        inks = [_ink_box(r) for r in renders]
        boxes = [b for b in inks if b]
        looks.append((camera_position(flat, view_angles), inks))
        pad = 24
        union = (max(min(b[0] for b in boxes) - pad, 0), max(min(b[1] for b in boxes) - pad, 0),
                 min(max(b[2] for b in boxes) + pad, RENDER), min(max(b[3] for b in boxes) + pad, RENDER))
        views.append((renders, news, union))

    cache = out / ".part_cache"
    timings["parts"] = _prime_thumbnails(flat, steps, cache, work, timeout)

    def thumbnail(stem: str, color: int) -> Image.Image:
        img, secs = part_thumbnail(stem, color, cache, work, timeout)
        timings["parts"] += secs
        return img

    cols, grid_rows, number_px, cell, row_h, count_px = LAYOUTS[steps_per_page]
    margin, foot = 40, 70
    panel_w, panel_h = (W - 2 * margin) // cols, (H - margin - foot) // grid_rows
    strip_x = number_px * 3 // 2 + 30  # the parts box starts right of the step number
    per_row = (panel_w - strip_x - 16) // cell
    kinds = [Counter((flat[i].stem, flat[i].color) for i in step.parts) for step in steps]
    strip_rows = [-(-len(k) // per_row) for k in kinds]
    # one scale for every step, from the smallest free area (the parts box varies by step)
    free = panel_h - (16 + max(strip_rows) * row_h + 24)
    # the two views sit side by side or one above the other, whichever draws them larger
    widths = [u[2] - u[0] for _, _, u in views]
    heights = [u[3] - u[1] for _, _, u in views]
    beside = min((panel_w - 30) / sum(widths), free / max(heights))
    stacked = min((panel_w - 30) / max(widths), free / sum(heights))
    scale = max(beside, stacked)

    number, small, label = _font(number_px, True), _font(30), _font(count_px, True)
    caption = _font(22)
    pages = [Image.open(cover_png).convert("RGB").resize(size)]
    say("instructions", f"laying out {len(steps)} steps, {steps_per_page} per page...")

    def new_page() -> tuple[Image.Image, ImageDraw.ImageDraw]:
        page = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(page)
        draw.text((W - 90, H - 55), str(len(pages) + 1), font=small, fill="#555555")
        pages.append(page)
        return page, draw

    corners = {}  # part index -> the eight corners of its box
    if zoom != "off":
        corners = {k: np.array(list(product(*zip(*_bounds(flat[k]))))) for step in steps for k in step.parts}

    def close_up(i: int, room: int):
        """framing.frame for step i, whose pictures have `room` pixels of height, or None for the whole model."""
        if zoom == "off":
            return None
        points = np.concatenate([corners[k] for k in steps[i].parts])
        regions, drawn = [], []
        for camera, inks in looks:
            ink = inks[i]
            if ink is None:
                return None
            ink = (max(ink[0] - 12, 0), max(ink[1] - 12, 0), min(ink[2] + 12, RENDER), min(ink[3] + 12, RENDER))
            drawn.append(ink)
            regions.append(framing.region(framing.project(points, camera, FOV, RENDER), ink,
                                          framing.pixels_per_ldu(camera, FOV, RENDER)))
        return framing.frame(regions, drawn, (panel_w - 30, room - CAPTION - 16), scale)

    for i, step in enumerate(steps):
        slot = i % steps_per_page
        if slot == 0:
            page, d = new_page()
        say("instructions", f"  page {len(pages)} (step {i + 1}/{len(steps)})")
        x, y = margin + (slot % cols) * panel_w, margin + (slot // cols) * panel_h
        if steps_per_page > 1:
            d.rectangle((x, y, x + panel_w, y + panel_h), outline="#999999", width=2)
        d.text((x + 16, y + 10), str(i + 1), font=number, fill="#1a1a1a")
        bottom = y + 16 + strip_rows[i] * row_h
        if bags > 1:  # in the column under the step number, left of the parts box
            opens = i == 0 or bag_of[i] != bag_of[i - 1]
            _bag_mark(d, bag_of[i], opens, (x + (strip_x - 8) // 2, d.textbbox((x + 16, y + 10), str(i + 1), font=number)[3] + 7),
                      label if opens else caption)
        d.rectangle((x + strip_x - 8, y + 12, x + panel_w - 12, bottom), outline="#333333", width=3)
        for k, ((stem, color), count) in enumerate(sorted(kinds[i].items())):
            thumb = thumbnail(stem, color)
            thumb.thumbnail((cell - 16, row_h - count_px - 18))
            cx, cy = x + strip_x + (k % per_row) * cell, y + 18 + (k // per_row) * row_h
            page.paste(thumb, (cx + (cell - 16 - thumb.width) // 2, cy + (row_h - count_px - 18 - thumb.height) // 2))
            d.text((cx + 6, cy + row_h - count_px - 14), f"{count}x", font=label, fill="#1a1a1a")
        room = y + panel_h - bottom
        near = close_up(i, room)
        step_scale, side_by_side, windows = near or (scale, beside >= stacked, [union for _, _, union in views])
        gap = 8 if near else 0
        tall = room - CAPTION if near else room  # a close-up fills its space, so keep the "back" caption clear of it
        pictures = []
        for (renders, news, _), window in zip(views, windows):
            picture = fade_old(renders[i], news[i])
            if near:  # a window can reach past the render; that is paper, not the black that crop() fills with
                picture = ImageOps.expand(picture, border=RENDER, fill="white")
                window = tuple(v + RENDER for v in window)
            picture = picture.crop(window)
            pictures.append(picture.resize((round(picture.width * step_scale), round(picture.height * step_scale)),
                                           Image.LANCZOS))
        if side_by_side:
            px = x + (panel_w - sum(v.width for v in pictures) - gap) // 2
            places = [(px, bottom + (tall - pictures[0].height) // 2),
                      (px + pictures[0].width + gap, bottom + (tall - pictures[1].height) // 2)]
        else:
            py = bottom + (tall - sum(v.height for v in pictures) - gap) // 2
            places = [(x + (panel_w - pictures[0].width) // 2, py),
                      (x + (panel_w - pictures[1].width) // 2, py + pictures[0].height + gap)]
        for picture, place in zip(pictures, places):
            page.paste(picture, place)
            if near:  # an edge shows that this is a close-up, cut out of the model
                d.rectangle((place[0], place[1], place[0] + picture.width - 1, place[1] + picture.height - 1),
                            outline="#c4c4c4", width=2)
        under = min(places[1][1] + pictures[1].height + 4, y + panel_h - 30)  # the model sits low in its box early on
        d.text((places[1][0] + pictures[1].width // 2 - 24, under), "back", font=caption, fill="#777777")

    _parts_pages(flat, thumbnail, new_page, size)

    say("instructions", f"writing {pdf.name}...")
    pages[0].save(pdf, "PDF", resolution=150, save_all=True, append_images=pages[1:])
    timings["total_pages"] = len(pages)
    return timings


def _bag_mark(d: ImageDraw.ImageDraw, bag: int, opens: bool, at: tuple[float, float], font) -> None:
    """Centred under `at`: a dark "Open bag N" box on a bag's first step, a quiet "bag N" on the rest."""
    text = f"Open\nbag {bag}" if opens else f"bag {bag}"
    style = {"font": font, "anchor": "ma", "align": "center", "spacing": 3}
    if opens:
        left, top, right, bottom = d.multiline_textbbox(at, text, **style)
        d.rectangle((left - 6, top - 4, right + 6, bottom + 4), fill="#1a1a1a")
    d.text(at, text, fill="white" if opens else "#777777", **style)


def parts_by_size(flat) -> list[tuple[str, str, list[tuple[int, int]]]]:
    """(part name, part stem, [(colour code, count), ...]) for every distinct part, colours most numerous first."""
    counts: dict[str, Counter] = {}
    for p in flat:
        counts.setdefault(p.stem, Counter())[p.color] += 1
    return sorted((brickagent.name(stem), stem, sorted(c.items(), key=lambda r: (-r[1], colour_name(r[0]))))
                  for stem, c in counts.items())


def _parts_pages(flat, thumbnail, new_page, size) -> None:
    """The closing inventory: one block per part size, one row per colour, in two columns, over as many pages as needed."""
    W, H = size
    top, bottom, margin = 170, H - 90, 60
    col_w, head_h, row_h = (W - 2 * margin) // 2, 90, 42
    title, head, font = _font(56, True), _font(32, True), _font(28)
    page = d = None
    col, y = 0, bottom  # forces the first page

    def start_page():
        nonlocal page, d
        page, d = new_page()
        d.text((margin, 60), f"All parts ({len(flat)})", font=title, fill="#1a1a1a")

    def header(name: str, stem: str, color: int, x: int, y: int) -> None:
        thumb = thumbnail(stem, color)
        thumb.thumbnail((90, head_h - 20))
        page.paste(thumb, (x, y + (head_h - 14 - thumb.height) // 2))
        text = name
        while d.textlength(text, font=head) > col_w - 130:
            text = text.rstrip(".")[:-4].rstrip() + "..."
        d.text((x + 100, y + 20), text, font=head, fill="#1a1a1a")
        d.line((x, y + head_h - 8, x + col_w - 30, y + head_h - 8), fill="#333333", width=3)

    def next_column():
        nonlocal col, y
        col = col + 1 if page is not None else 2
        if col > 1:
            start_page()
            col = 0
        y = top

    for name, stem, colours in parts_by_size(flat):
        # keep a block together when it fits in a column; a longer one carries over under a repeated header
        need = head_h + len(colours) * row_h
        if y + min(need, bottom - top) > bottom:
            next_column()
        header(name, stem, colours[0][0], margin + col * col_w, y)
        y += head_h
        for color, count in colours:
            if y + row_h > bottom:
                next_column()
                header(f"{name} (cont.)", stem, colours[0][0], margin + col * col_w, y)
                y += head_h
            x = margin + col * col_w
            d.rectangle((x + 10, y + 4, x + 38, y + 32), fill=colour_hex(color), outline="#333333")
            d.text((x + 56, y + 3), colour_name(color), font=font, fill="#1a1a1a")
            qty = f"{count}x"
            d.text((x + col_w - 40 - d.textlength(qty, font=font), y + 3), qty, font=font, fill="#1a1a1a")
            y += row_h
        y += 24


# ---------------------------------------------------------------- entry point

def make_instructions(model, out_dir, title: str, reference_image=None, *, cap: int = DEFAULT_CAP,
                      angles=(30, 45), scale: float | None = None,
                      views=("home", "front", "back"), timeout: float = 180, keep_work: bool = False,
                      backend: str = "own", steps_per_page: int = DEFAULT_STEPS_PER_PAGE, bags: int | None = None,
                      bag_pieces: int = DEFAULT_BAG_PIECES, zoom: str = DEFAULT_ZOOM) -> dict:
    """Build `<out_dir>/<slug>.mpd`, `_cover.png` and `_instructions.pdf` from a checked model.

    With `bags` > 1 the pages say which bag to open when (the "own" backend only). `bags` None chooses by the number of pieces
    (see auto_bags; one bag with another backend). `zoom` "auto" shows close-ups of each step's new parts in a big model
    ("own" backend only), "off" the whole model on every step.
    Returns the paths plus the step count, page count and LPub3D timings in seconds.
    """
    if steps_per_page not in LAYOUTS:
        raise ValueError(f"steps_per_page must be one of {', '.join(map(str, LAYOUTS))}, not {steps_per_page}")
    if zoom not in ZOOMS:
        raise ValueError(f"zoom must be one of {', '.join(ZOOMS)}, not {zoom!r}")
    if bags is not None and bags < 1:
        raise ValueError(f"bags must be at least 1, not {bags}")
    if bags is not None and bags > 1 and backend != "own":
        raise ValueError(f"bags needs the own backend, not {backend}")
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_").lower() or "model"
    work = out / f".work_{slug}"
    work.mkdir(exist_ok=True)

    flat, steps = order_steps(model, cap)
    say("instructions", f"{len(flat)} parts split into {len(steps)} building steps")
    automatic = bags is None
    if automatic:
        bags = auto_bags(len(flat), bag_pieces) if backend == "own" else 1
    used = max(bag_of_step([len(s.parts) for s in steps], bags), default=1)  # fewer than asked if steps run out
    if used > 1:
        say("instructions", describe_bags(used, len(flat), automatic))
    mpd = out / f"{slug}.mpd"
    text = emit_mpd(flat, steps, title, angles=angles, scale=scale)
    mpd.write_text(text)
    stepped = work / "model.mpd"  # LPub3D litters its folder with LPub3D/ and logs, so run it from the work dir
    stepped.write_text(text)
    full = work / "full.mpd"  # same model without step breaks, for the finished-model views
    full.write_text(emit_mpd(flat, steps, title, angles=angles, scale=scale, with_steps=False))

    timings, pngs = {}, {}
    for k, view in enumerate(views, 1):
        say("instructions", f"rendering cover picture {k}/{len(views)} ({view})...")
        pngs[view] = work / f"view_{view}.png"
        timings[f"render_{view}"] = lpub.render_png(full, pngs[view], viewpoint=view, work=work, timeout=timeout).seconds
    pdf = out / f"{slug}_instructions.pdf"
    cover = out / f"{slug}_cover.png"
    ref = Path(reference_image) if reference_image else None
    if backend == "own":
        compose_cover(title, pngs, parts_list(flat), cover, reference=ref,
                      note=f"Built in {used} bags" if used > 1 else "")
        booklet = build_booklet(flat, steps, title, cover, pdf, out, work, angles=angles, timeout=timeout,
                                steps_per_page=steps_per_page, bags=bags, zoom=zoom)
        timings.update({"step_renders": booklet["steps"], "part_thumbnails": booklet["parts"]})
        pages = booklet["total_pages"]
    else:  # LPub3D's own exporter; never pass fade flags (they persist in the user's LPub3D preferences)
        timings["pdf"] = lpub.export_pdf(stepped, pdf, work=work, timeout=timeout).seconds
        page = PdfReader(str(pdf)).pages[0].mediabox
        compose_cover(title, pngs, parts_list(flat), cover, reference=ref,
                      size=(1240, round(1240 * float(page.height) / float(page.width))))
        pages = prepend_cover(cover, pdf)
    if not keep_work:
        lpub.clean(work)
    return {"mpd": mpd, "pdf": pdf, "cover": cover, "steps": len(steps), "pages": pages, "parts": len(flat),
            "seconds": timings}


def main(argv: list[str] | None = None) -> None:
    from .samples import house

    argv = sys.argv[1:] if argv is None else argv
    out_dir = Path(argv[0]) if argv else Path("output")
    model = house()
    brickagent.check(model)
    info = make_instructions(model, out_dir, "Cottage")
    print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in info.items()}, indent=2))


if __name__ == "__main__":
    main()
