import brickagent
from brickagent import Assembly, move

from brickmagination.engine import validate
from brickmagination.joints import weak_joints


def one_stud_arm() -> Assembly:
    """A long plate held by a single 1x1, lying back over a long base so that nothing topples."""
    model = Assembly("arm")
    model.add("brick 2x8", pose=move(80, 0, 20), color="red")
    model.add("plate 1x1", pose=move(10, -8, 10), color="red")
    model.add("plate 2x8", pose=move(80, -16, 20), color="blue")
    return model


def test_heavy_reach_on_one_stud_is_flagged():
    joints = weak_joints(brickagent.connections(one_stud_arm()))
    assert [j["studs"] for j in joints] == [1]


def test_small_stack_is_not_flagged():
    model = Assembly("small")
    model.add("brick 2x2", color="red")
    model.add("plate 1x1", pose=move(10, -8, 10), color="red")
    assert weak_joints(brickagent.connections(model)) == []


def test_warnings_do_not_invalidate():
    report = validate(one_stud_arm())
    assert report.ok, report.issues
    assert len(report.warnings) == 1 and report.warnings[0].startswith("weak joint")
