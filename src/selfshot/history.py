"""Episode history and visual evidence used by the Self-Shot reviewer."""

from pathlib import Path

from . import recording
from .observation_images import _triptych_image
from .storage import checked

CAMERAS = ("cam_left_wrist", "cam_head", "cam_right_wrist")


def triptych(episode, frame):
    return _triptych_image(recording.images_at(episode, frame), CAMERAS)


def summary(rows):
    done = [r for r in rows if r["review"] == "done"]
    held = [r for r in rows if r["held"]]
    shown = done or held
    return dict(
        closures=len(rows),
        held=len(held),
        done=len(done),
        shown_kind="done" if done else "held" if held else None,
        shown_end=max((r["after"] for r in shown), default=None),
    )


def history(root, before):
    """experience.json of every finished episode of this campaign whose directory name sorts before `before`."""
    files = sorted(
        p for p in Path(root).glob("episode_*/learning/experience.json") if p.parent.parent.name < before
    )
    return [checked(p) for p in files]


def current_reference(root, case_name):
    """(directory, plan sha256) of the demonstration in force for an episode: the one the latest earlier episode left."""
    earlier = history(root, case_name)
    if not earlier or not earlier[-1].get("reference"):
        return None, None
    return Path(root) / earlier[-1]["reference"], earlier[-1]["reference_plan_sha256"]


def reopened(rows, item):
    """The step at which a gripper last reopened before this interaction began (0 when none had)."""
    return max([c["open"] for c in rows if c["open"] is not None and c["open"] <= item["begin"]] + [0])
