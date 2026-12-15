"""Detect gripper interactions from proprioceptive traces."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

CLOSED, OPEN = 0.7, 0.95  # measured finger opening (1 = fully open); same thresholds as the outcome card


RETREAT_M, SETTLE = 0.04, 40  # same as the outcome card


STALL, STALL_STEPS = 0.005, 3


ARMS = ("left", "right")


def interactions(grip, height):
    """Every closure of either hand in time order. grip/height: {arm: sequence over frames}."""
    found = []
    for arm in ARMS:
        g, z = [float(v) for v in grip[arm]], [float(v) for v in height[arm]]
        total, t = len(g), 0
        while t < total:
            if g[t] >= CLOSED:
                t += 1
                continue
            close = t
            begin = next(
                (s for s in range(close - 1, -1, -1) if g[s] >= OPEN), 0
            )  # last frame with the fingers still open
            while t < total and g[t] < OPEN:
                t += 1
            opened = t if t < total else None
            last = (opened if opened is not None else total) - 1
            held = next(
                (
                    s
                    for s in range(close, last - STALL_STEPS + 1)
                    if all(abs(g[s + k + 1] - g[s + k]) < STALL for k in range(STALL_STEPS))
                ),
                close,
            )
            release = None
            if (
                opened is not None
            ):  # first frame of the final opening ramp: the fingers still at their held width
                release = opened
                while release - 1 >= held and g[release] - g[release - 1] >= STALL:
                    release -= 1
            if opened is None:
                after = total - 1
            else:
                after = next(
                    (s for s in range(opened, min(opened + SETTLE, total)) if z[s] >= z[opened] + RETREAT_M),
                    min(opened + SETTLE, total - 1),
                )
            found.append(
                dict(arm=arm, begin=begin, close=close, held=held, release=release, open=opened, after=after)
            )
    found.sort(key=lambda e: e["close"])
    for index, item in enumerate(found):
        item.update(index=index + 1, of=len(found))
    return found


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


SHOWS = {
    "start": "the scene before the agent moved",
    "before": "the last shown observation before this gripper starts to close",
    "hold": "this gripper closed and holding",
    "result": "the result after this gripper opened and the hand withdrew",
    "end": "the scene at the end of the episode",
}


def observation_step(message):
    """(part index, step) of a TRAIN observation message, or None."""
    if message.get("role") != "user":
        return None
    for index, part in enumerate(message.get("content", [])):
        if part.get("type") == "input_text" and part["text"].startswith(
            '{"source": "TRAIN", "observation_step"'
        ):
            return index, json.loads(part["text"])["observation_step"]
    return None


def messages(child, plan, header, convert, **options):
    """The TRAIN block: RoboICL's own rendering of every chunk, repeated observations given once, RGB only at key frames."""
    from roboicl.policy.train_tool_reference import tool_reference_messages

    raw = tool_reference_messages(
        child,
        [],
        convert,
        {"passed": True},
        include_end_marker=False,
        include_result_observations=True,
        **options,
    )
    keys = {int(f): labels for f, labels in plan["key_frames"].items()}
    out, previous, shown = [], None, set()
    for message in raw:
        found = observation_step(message)
        if found is None:
            out.append(message)
            continue
        index, step = found
        if (
            step == previous
        ):  # this chunk starts where the previous one ended: that observation is already there
            continue
        previous = step
        message = deepcopy(message)
        content = message["content"]
        if step in keys:
            shown.add(step)
            label = {
                "source": "TRAIN_KEYFRAME",
                "observation_step": step,
                "shows": [
                    dict(label, shows=label.get("shows") or SHOWS[label["kind"]]) for label in keys[step]
                ],
            }
            content.insert(index + 1, {"type": "input_text", "text": json.dumps(label)})
        else:
            message["content"] = content = [part for part in content if part.get("type") != "input_image"]
        out.append(message)
    if shown != set(keys):
        raise ValueError("a key frame is not a rendered TRAIN observation: " + str(sorted(set(keys) - shown)))
    if plan.get("omit_end"):  # a part of a composed own reference: how that episode ended is not shown
        last = max(plan["starts"]) + plan["horizon"]
        found = observation_step(out[-1])
        if found is not None and found[1] == child["total_frames"] - 1 and found[1] != last:
            out.pop()
            if (
                out
                and out[-1].get("role") == "user"
                and all(
                    p.get("type") == "input_text" and p["text"].startswith("<TRAJECTORY_GAP>")
                    for p in out[-1]["content"]
                )
            ):
                out.pop()
    out[0]["content"] = deepcopy(header) + [{"type": "input_text", "text": plan["note"]}] + out[0]["content"]
    return out
