"""Read recorded policy observations and validate demonstration bundles."""

import hashlib
import json
import statistics
from pathlib import Path

from . import segments

HELD_WIDTH, LIFT_M = 0.05, 0.05


VERDICTS = ("done", "not_done", "unsure")


def measure(item, grip, height):
    """(median finger opening while closed after the stall, hand rise while closed) of one interaction."""
    end = item["open"] if item["open"] is not None else len(grip[item["arm"]]) - 1
    g, z = grip[item["arm"]], height[item["arm"]]
    width = statistics.median(g[item["held"] : max(end, item["held"] + 1)])
    return width, max(z[item["close"] : end + 1]) - z[item["close"]]


def frames(item, total):
    """The two frames the judge sees: fingers still open before the closure, and after the hand withdrew."""
    return item["begin"], min(item["after"], total - 1)


def read_episode(log):
    """States, decisions and observation offsets of one finished own episode. log: its astra log directory."""
    log = Path(log)
    grip, height, offsets, states, instruction = (
        {a: {} for a in segments.ARMS},
        {a: {} for a in segments.ARMS},
        {},
        {},
        None,
    )
    with (log / "observations.jsonl").open("rb") as stream:
        while True:
            position, line = stream.tell(), stream.readline()
            if not line:
                break
            # Discard the large RGB payload immediately. Keep offsets for the selected key frames.
            record = json.loads(line)
            step = record["step"]
            if not isinstance(record.get("images"), dict) or type(step) is not int or step in offsets:
                raise ValueError("Each observation needs images and a unique integer step")
            offsets[step], states[step], instruction = (
                position,
                record["state"],
                record.get("instruction", instruction),
            )
            for arm in segments.ARMS:
                grip[arm][step], height[arm][step] = (
                    record["state"][f"{arm}_ee_joint_state"][0],
                    record["state"][f"{arm}_ee_pose"][2],
                )
    if not offsets:
        raise ValueError("The recording contains no observations")
    total = max(offsets) + 1
    if total != len(offsets) or min(offsets) != 0:
        raise ValueError("own episode has missing observation steps")

    def series(d):
        return [d[t] for t in range(total)]

    def rows(filename):
        with (log / filename).open() as stream:
            return [json.loads(line) for line in stream if line.strip()]

    decisions = rows("decisions.jsonl")
    results = rows("tool_results.jsonl")
    chunks, executed = {}, {}  # executed: the action row executed at each step, whichever chunk issued it
    command = {
        a: {} for a in segments.ARMS
    }  # command_closures: the gripper value of the action executed at each step
    for d, r in zip(decisions, results):
        start, end = r["executed_step_interval"]
        first = (r.get("executed_prediction_indices_inclusive") or [0])[0]
        for k in range(end - start):
            if first + k < len(d["requested_tensor"]):
                row = d["requested_tensor"][first + k]
                command["left"][start + k], command["right"][start + k] = (
                    row[6],
                    row[13],
                )  # [T,14]: left arm 0-6, right arm 7-13
                executed[start + k] = row
        if (
            d["step"] == start
            and r["executed_steps"] == r["predicted_steps"] == len(d["requested_tensor"]) == end - start
            and r["executed_prediction_indices_inclusive"] == [0, end - start - 1]
        ):
            chunks[start] = d["requested_tensor"]  # a chunk executed whole; interrupted chunks are not shown
    issued = {}
    for (
        arm
    ) in segments.ARMS:  # a step without a recorded action keeps the last command (open before the first)
        issued[arm], value = [], 1.0
        for t in range(total - 1):
            value = command[arm].get(t, value)
            issued[arm].append(value)
    return dict(
        log=log,
        total=total,
        instruction=instruction,
        offsets=offsets,
        states=states,
        chunks=chunks,
        executed=executed,
        command=issued,
        grip={a: series(grip[a]) for a in segments.ARMS},
        height={a: series(height[a]) for a in segments.ARMS},
    )


def images_at(episode, step):
    with (episode["log"] / "observations.jsonl").open("rb") as stream:
        stream.seek(episode["offsets"][step])
        return json.loads(stream.readline())["images"]


COMPOSED = "self_compose_v1"


def parts(child, plan):
    """[(child, plan)] of every part: one for a single-episode reference, one per part for a composed one."""
    if plan.get("schema") == COMPOSED:
        return list(zip(child["parts"], plan["parts"]))
    return [(child, plan)]


def listed_frames(plan):
    """The key frames of a reference for a protocol or a log: frame numbers, or [part, frame] pairs for a composed one."""
    if plan.get("schema") == COMPOSED:
        return [
            [i, int(f)] for i, part in enumerate(plan["parts"]) for f in sorted(part["key_frames"], key=int)
        ]
    return sorted(int(f) for f in plan["key_frames"])


def load(directory):
    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text())
    body = {k: v for k, v in plan.items() if k != "sha256"}
    if (
        hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != plan["sha256"]
        or segments.file_sha(directory / "self_reference.json") != plan["reference_file_sha256"]
    ):
        raise ValueError("self-segment reference changed after it was built")
    child = json.loads((directory / "self_reference.json").read_text())
    if plan.get("schema") == COMPOSED and len(child.get("parts", [])) != len(plan["parts"]):
        raise ValueError("self-segment reference and plan differ")
    for c, part in parts(child, plan):
        if [e["frame"] for e in c["examples"]] != part["starts"] or c["sha256"] != part["source_sha256"]:
            raise ValueError("self-segment reference and plan differ")
    return child, plan
