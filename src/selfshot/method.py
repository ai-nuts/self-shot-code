"""Slice, Judge, Compose, and Revise from the Self-Shot research implementation."""

import hashlib
import json
import os
from pathlib import Path

from . import history, prompts, recording, segments
from .storage import checked, read, seal, write

REVIEW_VERSION = 9
HELD_WIDTH = recording.HELD_WIDTH  # held: median finger opening while closed
HELD_LIFT = 0.0  # held: rise of the hand while closed
CLOTH_LIFT = (
    recording.LIFT_M
)  # when no closure stalls the fingers, closures followed by this rise are reviewed
MAX_REVIEWED = 16  # interactions in one Judge call (two scenes each)
R = 3  # probation: misses in a row that set the sources of a self-shot aside
IMAGE_BUDGET = 20  # images in the self-shot
ENDING_CHUNKS = 4  # action chunks of the ending shown after a complete episode
LIVE_ANCHORS = 12  # live-memory chunks with a self-shot in the context, as in RoboICL's one-shot setting
LIVE_EMPTY = 25  # live-memory chunks with an empty context, as in RoboICL's zero-shot setting
STATES = ("met", "not_met", "unclear")
ABOUT = ("objects", "robot", "means")
MAX_REQUIREMENTS = 8
MAX_STEPS = 12  # required steps the interaction Judge may list
STEP_IDS = tuple(f"s{n}" for n in range(1, MAX_STEPS + 1))


MAX_TRACE = 10  # interactions whose release and result scenes the trace judge gets (two images each)
REVIEWED = ("done", "redone", "not_done", "unsure")


def trace_rows(rows, cap=MAX_TRACE):
    """The interactions whose scenes the trace judge gets: for every required step the last two reviewed interactions that
    concern it (a handover and the placement that followed, or a failed attempt and the last one), in time order; when that
    is more than `cap`, the latest. Interactions the first Judge tied to no step are left out."""
    by_step = {}
    for r in rows:
        if r.get("review") in REVIEWED and r.get("step") and r.get("open") is not None:
            by_step.setdefault(r["step"], []).append(r)
    chosen = sorted(
        (r for group in by_step.values() for r in sorted(group, key=lambda r: r["close"])[-2:]),
        key=lambda r: r["close"],
    )
    return chosen[-cap:]


def episode_judge_content(episode, rows, doc):
    """Show the opening, release and result frames, then the final view."""
    last = episode["total"] - 1
    report = dict(
        instruction=episode["instruction"],
        task_documentation=doc,
        interactions=[
            dict(
                id=r["id"],
                arm=r["arm"],
                held=r["held"],
                review=r["review"],
                seen=r["seen"],
                **({"strokes": r["strokes"]} if r.get("kind") == "strokes" else {}),
            )
            for r in rows
        ],
    )
    content = [
        {"type": "input_text", "text": json.dumps(report)},
        {"type": "input_text", "text": "Opening scene: the three cameras before the robot moved."},
        {"type": "input_image", "image_url": history.triptych(episode, 0), "detail": "high"},
    ]
    for r in trace_rows(rows):
        result = min(max(int(r["after"]), int(r["open"])), last)
        run = r.get("kind") == "strokes"
        scenes = (
            ["the hand at its lowest point in the last stroke", "result: after the hand came back up"]
            if run
            else ["release: the gripper reopened", "result: after the hand withdrew"]
        )
        content += [
            {
                "type": "input_text",
                "text": json.dumps(
                    {
                        "interaction_id": r["id"],
                        "arm": r["arm"],
                        "step": r.get("step_name", r["step"]),
                        **({"strokes": r["strokes"]} if run else {}),
                        "scenes": scenes,
                    }
                ),
            },
            {
                "type": "input_image",
                "image_url": history.triptych(episode, int(r["release"] if run else r["open"])),
                "detail": "high",
            },
            {"type": "input_image", "image_url": history.triptych(episode, result), "detail": "high"},
        ]
    return content + [
        {"type": "input_text", "text": "Final scene: the three cameras at the last recorded step."},
        {"type": "input_image", "image_url": history.triptych(episode, last), "detail": "high"},
    ]


JUDGE_VARIANT = "trace"


# Slice and Judge (interactions)
# Group repeated taps and presses into strokes when there is no grasp to review.
STROKE_M = 0.02  # a stroke: the hand goes down by at least this and comes back up by at least this
STROKE_XY = 0.03  # strokes of one run: lowest points within this horizontal distance of the run's first
STROKE_GAP = 20  # ... and each begins within this many steps after the one before ended
STROKE_SHORT = (
    0.015  # a stroke that stops this far above the lowest point of its run did not reach it: not counted
)
STROKE_STILL = 3  # the gripper command does not change within this many steps of the lowest point (else: a grasp or a release)


def strokes(episode):
    """Runs of down-and-up strokes of each hand with the gripper command unchanged, in time order, as interactions():
    begin/close the step the hand starts down (first stroke), held its lowest point there, release the lowest point of the
    last stroke, open/after the step the hand is back up. Also kind 'strokes', strokes (the count) and bottoms (the steps).
    A run: strokes of one hand that follow one another at one place, with no stroke of the other hand in between. A stroke
    that stops more than STROKE_SHORT above the lowest point of its run did not reach what the others reached (the hand
    dipping on its way there) and is not counted."""
    total, single = episode["total"], []
    height = {arm: [float(v) for v in episode["height"][arm]] for arm in segments.ARMS}

    def place(arm, t):
        return tuple(float(v) for v in episode["states"][t][f"{arm}_ee_pose"][:2])

    for arm in segments.ARMS:
        z, command = height[arm], episode["command"][arm]
        top, t = 0, 1
        while t < total:
            if z[t] > z[top]:
                top = t
            if (
                z[top] - z[t] >= STROKE_M
            ):  # the hand is on its way down: follow it to the lowest point and back up
                low, s = t, t
                while s < total and z[s] - z[low] < STROKE_M:
                    if z[s] < z[low]:
                        low = s
                    s += 1
                if s >= total:
                    break
                while s + 1 < total and z[s + 1] > z[s]:  # ... up to where it stops rising
                    s += 1
                start = max(
                    k for k in range(top, t) if z[top] - z[k] < STROKE_M / 4
                )  # the last step still at the top: a pause is not part of the stroke
                window = command[max(low - STROKE_STILL, 0) : min(low + STROKE_STILL, len(command))]
                if (
                    len(set(v < 0.5 for v in window)) <= 1
                ):  # the gripper neither closed nor opened at the lowest point
                    single.append(dict(arm=arm, top=start, low=low, up=s))
                top = t = s
            t += 1
    found, run = [], []
    for stroke in sorted(single, key=lambda x: x["low"]) + [None]:
        near = (
            stroke
            and run
            and stroke["arm"] == run[0]["arm"]
            and stroke["top"] - run[-1]["up"] <= STROKE_GAP
            and sum(
                (a - b) ** 2
                for a, b in zip(place(stroke["arm"], stroke["low"]), place(run[0]["arm"], run[0]["low"]))
            )
            ** 0.5
            <= STROKE_XY
        )
        if run and not near:
            z = height[run[0]["arm"]]
            floor = min(z[x["low"]] for x in run)
            run = [x for x in run if z[x["low"]] - floor <= STROKE_SHORT]
            found.append(
                dict(
                    arm=run[0]["arm"],
                    kind="strokes",
                    strokes=len(run),
                    bottoms=[x["low"] for x in run],
                    begin=run[0]["top"],
                    close=run[0]["top"],
                    held=run[0]["low"],
                    release=run[-1]["low"],
                    open=run[-1]["up"],
                    after=run[-1]["up"],
                )
            )
            run = []
        if stroke:
            run.append(stroke)
    return sorted(found, key=lambda e: e["close"])


def judge_frames(item, total):
    """The scenes the interaction Judge sees: for a closure as before (recording.frames); for a run of strokes the hand
    before it went down, at its lowest point in the first stroke, and after it came back up."""
    if item.get("kind") == "strokes":
        return item["begin"], item["held"], min(item["after"], total - 1)
    return recording.frames(item, total)


def held(width, lift):
    return width >= HELD_WIDTH and lift >= HELD_LIFT


def settle(found):
    """The result scene of an interaction must show what THAT interaction did: `after` (the hand withdrawn, or SETTLE steps
    after the gripper opened) is cut back to the frame before the same gripper next closes. The uncut value stays in
    after_uncut. found: segments.interactions(), changed in place and returned."""
    for item in found:
        following = [o["begin"] for o in found if o["arm"] == item["arm"] and o["close"] > item["close"]]
        if item["open"] is not None and following and item["after"] > min(following):
            item["after_uncut"], item["after"] = item["after"], max(min(following), item["open"])
    return found


def interaction_schema(ids):
    from .review import _obj

    def s(n):
        return {"type": "string", "maxLength": n}

    return _obj(
        {
            "steps": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_STEPS,
                "items": _obj({"step_id": {"type": "string", "enum": list(STEP_IDS)}, "step": s(120)}),
            },
            "interactions": {
                "type": "array",
                "minItems": len(ids),
                "maxItems": len(ids),
                "items": _obj(
                    {
                        "interaction_id": {"type": "string", "enum": ids},
                        "seen": s(200),
                        "verdict": {"type": "string", "enum": list(recording.VERDICTS)},
                        "step": {"type": "string", "enum": list(STEP_IDS) + ["none"]},
                    }
                ),
            },
        }
    )


def once_per_step(verdicts, steps):
    """D_e counts required steps: of the interactions judged done that concern the same listed step, the last one stays done
    and the earlier ones become 'redone'. verdicts: {interaction id: {'verdict', 'seen', 'step'}} (ids sort in time order);
    steps: {step id: name}. A done interaction that names no listed step is kept as it is. Returns a new dict."""
    out, last = {}, {}
    for name in sorted(verdicts):
        v = dict(verdicts[name])
        v["step"] = v.get("step") if v.get("step") in steps else None
        if v["verdict"] == "done" and v["step"]:
            last[v["step"]] = name
        out[name] = v
    for name, v in out.items():
        if v["verdict"] == "done" and v["step"] and last[v["step"]] != name:
            v.update(verdict="redone", redone_by=last[v["step"]])
    return out


def judge_interactions(work, instruction, doc, items, triptych):
    """The first call of a review. Returns ({interaction id: {'verdict', 'seen', 'step', ['redone_by']}}, {step id: name}).
    Use two scenes per interaction, the list of required steps and, for each
    interaction, the step it concerns; then once_per_step."""
    from .review import _call

    if not items:
        return {}, {}
    ids = [f"i{item['index']:02d}" for item in items]
    content = [
        {
            "type": "input_text",
            "text": json.dumps(
                {"instruction": instruction, "task_documentation": doc, "interactions": len(items)}
            ),
        }
    ]
    for name, item in zip(ids, items):
        if item.get("kind") == "strokes":
            content.append(
                {
                    "type": "input_text",
                    "text": json.dumps(
                        {
                            "interaction_id": name,
                            "arm": item["arm"],
                            "kind": "strokes",
                            "strokes": item["strokes"],
                            "scenes": [
                                "before the hand went down",
                                "the hand at its lowest point (first stroke)",
                                "after the hand came back up",
                            ],
                        }
                    ),
                }
            )
        else:
            content.append(
                {
                    "type": "input_text",
                    "text": json.dumps(
                        {
                            "interaction_id": name,
                            "arm": item["arm"],
                            "scenes": ["before the gripper closed", "after the hand withdrew"],
                        }
                    ),
                }
            )
        content += [
            {"type": "input_image", "image_url": triptych(f), "detail": "high"} for f in item["judge_frames"]
        ]
    instructions = prompts.INTERACTION_JUDGE + (
        prompts.STROKES_INTERACTION if any(i.get("kind") == "strokes" for i in items) else ""
    )
    result = _call(
        work,
        "judge_interactions",
        instructions=instructions,
        content=content,
        tool_name="report_interactions",
        schema=interaction_schema(ids),
    )
    steps = {x["step_id"]: x["step"] for x in result["steps"]}
    return once_per_step(
        {
            r["interaction_id"]: dict(verdict=r["verdict"], seen=r["seen"], step=r["step"])
            for r in result["interactions"]
        },
        steps,
    ), steps


def slice_episode(work, log, doc):
    """Slice one finished own episode and judge its interactions (the first call of a review, cached). Returns (episode,
    rows): every closure with id, held, width, lift_m, review ('done' / 'redone' / 'not_done' / 'unsure' / 'not_reviewed' /
    'unfinished'), seen and step (the required step it concerns, when the Judge named one). Reviewed: the held closures that reopened; when no closure stalled the fingers at all (cloth),
    those followed by a rise of CLOTH_LIFT, which stay held=False. More than MAX_REVIEWED: the widest finger openings are
    kept, then the largest rises, in time order. A gripper still closed at the end has no result and is 'unfinished'."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    episode = recording.read_episode(log)
    found = settle(segments.interactions(episode["grip"], episode["height"]))
    sizes = {i["index"]: recording.measure(i, episode["grip"], episode["height"]) for i in found}
    kept = {i["index"] for i in found if held(*sizes[i["index"]])}
    cloth = (
        set()
        if any(w >= HELD_WIDTH for w, _ in sizes.values())
        else {n for n, (_, lift) in sizes.items() if lift >= CLOTH_LIFT}
    )
    finished = [i for i in found if i["index"] in (kept or cloth) and i["open"] is not None]
    if not finished:  # no closure to review; runs of strokes with the gripper unchanged are the interactions
        runs = strokes(episode)
        if runs:
            names = {id(i): i["index"] for i in found}
            found = sorted(found + runs, key=lambda e: e["close"])
            for index, item in enumerate(found):
                item.update(index=index + 1, of=len(found))
            sizes = {i["index"]: recording.measure(i, episode["grip"], episode["height"]) for i in found}
            kept, cloth = {i["index"] for i in found if id(i) in names and names[id(i)] in kept}, set()
            finished = runs  # more than MAX_REVIEWED: the earliest are kept (the rule below)
    if len(finished) > MAX_REVIEWED:
        keep = {
            i["index"]
            for i in sorted(
                finished, key=lambda i: (-sizes[i["index"]][0], -sizes[i["index"]][1], i["index"])
            )[:MAX_REVIEWED]
        }
        finished = [i for i in finished if i["index"] in keep]
    verdicts, steps = judge_interactions(
        work,
        episode["instruction"],
        doc,
        [dict(i, judge_frames=judge_frames(i, episode["total"])) for i in finished],
        lambda frame: history.triptych(episode, frame),
    )
    rows = []
    for item in found:
        name, (width, lift) = f"i{item['index']:02d}", sizes[item["index"]]
        verdict, unfinished = verdicts.get(name, {}), item["index"] in kept and item["open"] is None
        rows.append(
            dict(
                item,
                id=name,
                held=item["index"] in kept,
                held_frame=item["held"],
                width=round(float(width), 3),
                lift_m=round(float(lift), 3),
                review="unfinished" if unfinished else verdict.get("verdict", "not_reviewed"),
                seen="the gripper was still closed when the episode ended"
                if unfinished
                else verdict.get("seen", ""),
                **(
                    {"step": verdict["step"], "step_name": steps[verdict["step"]]}
                    if verdict.get("step")
                    else {}
                ),
                **({"redone_by": verdict["redone_by"]} if verdict.get("redone_by") else {}),
                **({"reviewed_without_hold": True} if item["index"] in cloth and name in verdicts else {}),
            )
        )
    write(
        work / "assessment.json",
        dict(
            log=os.path.relpath(log, work),
            total=episode["total"],
            instruction=episode["instruction"],
            interactions=rows,
            verdicts=verdicts,
            steps=steps,
            rule=dict(
                review_version=REVIEW_VERSION,
                held_width=HELD_WIDTH,
                held_lift_m=HELD_LIFT,
                cloth_lift_m=CLOTH_LIFT,
                max_reviewed=MAX_REVIEWED,
            ),
        ),
    )
    return episode, rows


# Judge (episode)
def judge_schema():
    from .review import _obj

    def s(n):
        return {"type": "string", "maxLength": n}

    return _obj(
        {
            "requirements": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_REQUIREMENTS,
                "items": _obj(
                    {
                        "requirement": s(200),
                        "about": {"type": "string", "enum": list(ABOUT)},
                        "state": {"type": "string", "enum": list(STATES)},
                        "seen": s(250),
                        "interactions": s(120),
                    }
                ),
            }
        }
    )


def verdict(requirements):
    """c_e and the counted requirements not judged met. Counted: those about the objects; a requirement about the robot's own
    end state, and one about the means, is recorded (not_counted) and decides nothing. Unclear counts as unmet;
    with nothing counted c_e is 0."""
    counted = [r for r in requirements if r.get("about", "objects") not in ("robot", "means")]
    unmet = [dict(requirement=r["requirement"], state=r["state"]) for r in counted if r["state"] != "met"]
    return dict(
        complete=bool(counted) and not unmet,
        unmet=unmet,
        not_counted=[
            dict(
                requirement=r["requirement"],
                state=r["state"],
                **({"about": "means"} if r.get("about") == "means" else {}),
            )
            for r in requirements
            if r.get("about") in ("robot", "means")
        ],
    )


def episode_instructions(rows):
    """Describe stroke evidence only when the episode contains strokes."""
    return prompts.EPISODE_JUDGE_TRACE + (
        prompts.STROKES_EPISODE if any(r.get("kind") == "strokes" for r in rows) else ""
    )


def judge_episode(work, episode, rows, doc):
    """Judge task completion from the camera trace and interaction evidence."""
    from .review import _call

    Path(work).mkdir(parents=True, exist_ok=True)
    content = episode_judge_content(episode, rows, doc)
    result = _call(
        work,
        "judge_episode",
        instructions=episode_instructions(rows),
        content=content,
        tool_name="report_final_scene",
        schema=judge_schema(),
    )
    return dict(
        requirements=result["requirements"], **verdict(result["requirements"]), judge_variant=JUDGE_VARIANT
    )


def live_anchors(reference):
    """Live-memory chunks of the next episode: RoboICL's one-shot budget under a self-shot, its zero-shot budget without."""
    return LIVE_ANCHORS if reference else LIVE_EMPTY


# Compose
def done(record):
    """D_e: the interactions of an episode judged done, in the order they happened."""
    return [x for x in record["rows"] if x["review"] == "done"]


def t_end(record):
    """t_e: the step at which the last interaction judged done ended."""
    return min(done(record)[-1]["after"], record["total"] - 1)


def align_schema(table, local):
    from .review import _obj

    return _obj(
        {
            "steps": {
                "type": "array",
                "minItems": len(local),
                "maxItems": len(local),
                "items": _obj(
                    {
                        "step_id": {"type": "string", "enum": list(local)},
                        "same_as": {"type": "string", "enum": [t["id"] for t in table] + ["new"]},
                    }
                ),
            }
        }
    )


def merge_steps(table, steps, answer):
    """The stream-wide step table after one episode. table: [{'id', 'name'}]; steps: {local step id: name} as the Judge listed
    them; answer: {local id: an id of the table or 'new'}. A local step keeps the id it was matched to unless that id is
    unknown or already taken by an earlier local step; otherwise it is added as k<n>. Returns ({local id: table id}, table)."""
    table, known, taken, mapping = [dict(t) for t in table], {t["id"] for t in table}, set(), {}
    for local in sorted(steps, key=lambda s: STEP_IDS.index(s) if s in STEP_IDS else len(STEP_IDS)):
        same = answer.get(local)
        if same not in known or same in taken:
            same = f"k{len(table) + 1}"
            table.append(dict(id=same, name=steps[local]))
        taken.add(same)
        mapping[local] = same
    return mapping, table


def align_steps(work, instruction, table, steps):
    """Match the steps the Judge listed for one episode to the stream-wide table: one text-only model call, cached
    in work; none for the first episode. Returns ({local step id: table id}, table)."""
    from .review import _call

    answer = {}
    if table and steps:
        local = sorted(steps, key=lambda s: STEP_IDS.index(s) if s in STEP_IDS else len(STEP_IDS))
        Path(work).mkdir(parents=True, exist_ok=True)
        report = dict(
            instruction=instruction,
            steps_so_far=table,
            new_episode_steps=[dict(step_id=s, step=steps[s]) for s in local],
        )
        result = _call(
            work,
            "align_steps",
            instructions=prompts.ALIGN_STEPS,
            content=[{"type": "input_text", "text": json.dumps(report)}],
            tool_name="report_step_matches",
            schema=align_schema(table, local),
        )
        answer = {x["step_id"]: x["same_as"] for x in result["steps"]}
    return merge_steps(table, steps, answer)


def compose(records):
    """The candidate self-shot over the given episodes (those not set aside), or None when nothing can be shown. records:
    [{'episode', 'episode_index', 'rows', 'total', 'complete', 'renderable'}], oldest first; a done row may carry 'canon', its
    step in the stream-wide table. Returns dict(kind, parts=[[episode name, [interaction ids]]], rank, sources, shown_done):
    rank orders candidates in Revise, shown_done is the number of completed steps the self-shot shows (the bar of the miss
    rule)."""
    records = [r for r in records if r.get("renderable", True)]
    complete = [r for r in records if r["complete"] and done(r)]
    if complete:
        best = min(complete, key=lambda r: (t_end(r), r["episode_index"]))
        ids = [x["id"] for x in done(best)]
        return dict(
            kind="complete",
            parts=[[best["episode"], ids]],
            rank=[1, -t_end(best)],
            sources=[best["episode"]],
            shown_done=len(ids),
        )
    steps = max((len(done(r)) for r in records), default=0)
    if steps:

        def cost(r, x):
            return x["after"] - history.reopened(r["rows"], x)

        base = min(
            (r for r in records if len(done(r)) == steps), key=lambda r: (t_end(r), r["episode_index"])
        )
        chosen, previous = [], None
        for x in done(base):  # each step the base completed once, in the order it completed them
            same = [
                (r, y)
                for r in records
                if r is not base
                for y in done(r)
                if x.get("canon") and y.get("canon") == x["canon"]
            ]
            pick, y = min(
                [(base, x)] + same,
                key=lambda ry: (
                    cost(*ry),
                    ry[0]["episode"] != previous,
                    ry[0] is not base,
                    ry[0]["episode_index"],
                ),
            )
            chosen.append((pick, y["id"]))
            previous = pick["episode"]
        parts = []
        for record, rid in chosen:
            if parts and parts[-1][0] == record["episode"]:
                parts[-1][1].append(rid)
            else:
                parts.append([record["episode"], [rid]])
        order = {r["episode"]: [x["id"] for x in r["rows"]] for r in records}
        parts = [
            [name, sorted(ids, key=order[name].index)] for name, ids in parts
        ]  # one episode's interactions in its own order
        return dict(
            kind="steps",
            parts=parts,
            rank=[0, steps],
            sources=sorted({name for name, _ in parts}),
            shown_done=steps,
        )
    held = [r for r in records if any(x["held"] for x in r["rows"])]
    if not held:
        return None
    best = max(held, key=lambda r: (sum(bool(x["held"]) for x in r["rows"]), -r["episode_index"]))
    return dict(
        kind="held",
        parts=[[best["episode"], [x["id"] for x in best["rows"] if x["held"]]]],
        rank=[0, 0],
        sources=[best["episode"]],
        shown_done=0,
    )


# Revise
def revise(state, set_aside, records):
    """One Revise step after the newest episode (records[-1]) was reviewed. state: the self-shot that episode read (a
    compose() result plus 'misses', or None); set_aside: episode names already set aside. Returns (new state or None,
    set_aside, info). The new state is a fresh candidate (misses 0, no 'built' key) or the old one with its miss count."""
    newest, set_aside = records[-1], list(set_aside)
    info = dict(
        read=dict(kind=state["kind"], sources=state["sources"], shown_done=state["shown_done"])
        if state
        else None
    )
    misses = None
    if state:
        if state["kind"] == "complete":  # it showed the whole task, and the task was not completed
            miss = not newest["complete"]
        else:
            miss = (not newest["complete"]) and len(done(newest)) < state["shown_done"]
        misses = state["misses"] + 1 if miss else 0
        info.update(miss=miss, misses=misses)
    failed = bool(state) and misses >= R
    if failed:
        set_aside += [name for name in state["sources"] if name not in set_aside]
    candidate = compose([r for r in records if r["episode"] not in set_aside])
    info.update(
        probation_failed=failed, set_aside=set_aside, candidate=dict(candidate) if candidate else None
    )
    if failed:
        info["decision"] = f"{R} misses in a row: its source episodes are set aside" + (
            "" if candidate else " and none remains, the context is empty"
        )
        return (dict(candidate, misses=0) if candidate else None), set_aside, info
    if candidate and (state is None or candidate["rank"] > state["rank"]):
        info["decision"] = (
            "the first self-shot"
            if state is None
            else "the candidate ranks higher and replaces the self-shot"
        )
        return dict(candidate, misses=0), set_aside, info
    info["decision"] = "nothing to show yet" if state is None else "the self-shot stays in force"
    return (dict(state, misses=misses) if state else None), set_aside, info


def ending(chunks, horizon, total, last):
    """The ending of a complete episode: the last ENDING_CHUNKS whole chunks that start after its last done interaction ended."""
    return sorted(s for s in chunks if s >= last and s + horizon <= total - 1)[-ENDING_CHUNKS:]


def opening(episode):
    """The chunk an episode opens with: its first chunk as issued when that was executed whole; else the action rows that were
    executed at its first `horizon` steps (the executed rows of the interrupted chunk, then rows of the chunk(s) issued
    next); None when a step among them has no recorded executed action (the episode cannot be rendered)."""
    chunks, executed = episode["chunks"], episode.get("executed") or {}
    if 0 in chunks:
        return chunks[0]
    horizon = len(next(iter(chunks.values()))) if chunks else 0
    return (
        [executed[t] for t in range(horizon)]
        if horizon and all(t in executed for t in range(horizon))
        else None
    )


def part_frames(starts, horizon, total, budget, end):
    """Evenly spaced chunk boundaries of one part, first and last included; with end, also the final frame of the episode."""
    bounds = sorted(set(starts) | {s + horizon for s in starts})
    count = max(1, min(budget - (1 if end else 0), len(bounds)))
    pick = (
        sorted({bounds[round(i * (len(bounds) - 1) / (count - 1))] for i in range(count)})
        if count > 1
        else bounds[:1]
    )
    frames = {
        f: [dict(kind="uniform", shows="an evenly spaced observation of the shown chunks")] for f in pick
    }
    frames[pick[0]] = [dict(kind="start", shows="the scene before you moved in that episode")]
    if end:
        frames.setdefault(total - 1, []).append(dict(kind="end", shows=prompts.END_COMPLETE))
    elif len(pick) > 1:
        frames[pick[-1]] = [
            dict(kind="result", shows="the result of the last interaction shown from that episode")
        ]
    return dict(sorted(frames.items()))


def build(task, records, chosen, output, horizon, root_name, budget=IMAGE_BUDGET):
    """Write <output>/self_reference.json and plan.json (recording.load reads them) for a compose() result. records as for
    compose(), each also with 'log' and 'unmet'. Returns the plan, or None when the parts do not fit the image budget."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    by_name = {r["episode"]: r for r in records}
    whole = chosen["kind"] == "complete"
    drafts = []
    for name, ids in chosen["parts"]:
        record, episode = by_name[name], recording.read_episode(by_name[name]["log"])
        rows, total, chunks = record["rows"], episode["total"], episode["chunks"]
        if not opening(episode):
            raise ValueError("the first action chunk of a source episode cannot be shown: " + name)
        shown, starts = [r for r in rows if r["id"] in ids], {0}
        for item in shown:
            begin = history.reopened(rows, item)
            starts |= {
                s for s in chunks if s + horizon > begin and s < item["after"] and s + horizon <= total - 1
            }
        tail = ending(chunks, horizon, total, max(r["after"] for r in shown)) if whole else []
        joined = (
            0 not in chunks
        )  # the opening is the executed rows of steps 0..horizon-1: a chunk that starts
        starts = {
            s for s in starts | set(tail) if s == 0 or s >= horizon or not joined
        }  # inside them is not shown again
        drafts.append(
            dict(
                name=name,
                record=record,
                episode=episode,
                shown=shown,
                starts=sorted(starts),
                ending=tail,
                joined=joined,
            )
        )
    weights = [len(set(d["starts"]) | {s + horizon for s in d["starts"]}) for d in drafts]
    shares = [max(2, round(budget * w / sum(weights))) for w in weights]
    while sum(shares) > budget and max(shares) > 2:
        shares[shares.index(max(shares))] -= 1
    if sum(shares) > budget:
        return None
    listed = []
    for n, d in enumerate(drafts):
        for r in d["shown"]:
            listed.append(
                dict(
                    interaction=f"{len(listed) + 1}",
                    part=n + 1,
                    source_episode=d["record"]["episode_index"] + 1,
                    arm=r["arm"],
                    # a run of strokes is named as what it is; the hand goes down at one step and is back up at the other
                    **(
                        dict(
                            kind="a run of down-and-up strokes of the hand at one place, gripper unchanged",
                            strokes=r["strokes"],
                            goes_down_at_step=r["close"],
                            back_up_at_step=r["open"],
                        )
                        if r.get("kind") == "strokes"
                        else dict(closes_at_step=r["close"], opens_at_step=r["open"])
                    ),
                    review="completed a required step"
                    if r["review"] == "done"
                    else "completed a step that a later interaction completed again"
                    if r["review"] == "redone"
                    else "held, but did not complete a step (" + r["review"] + ")",
                    seen=r["seen"],
                )
            )
    for item in listed:
        item["interaction"] += f" of {len(listed)}"
    note = (
        {"complete": prompts.NOTE_COMPLETE, "held": prompts.NOTE_HELD}.get(chosen["kind"], prompts.NOTE_STEPS)
        + prompts.NOTE_COMMON
        + json.dumps(listed)
    )
    for d in drafts:
        if d["joined"]:
            note += prompts.NOTE_INTERRUPTED.format(n=d["record"]["episode_index"] + 1, rows=horizon)
    unmet = None
    if (
        not whole
    ):  # an incomplete source: the requirements its final-scene review did not judge met; never a score
        unmet = [
            dict(source_episode=d["record"]["episode_index"] + 1, requirements=d["record"].get("unmet") or [])
            for d in drafts
        ]
        note += " NOT_MET: " + json.dumps(unmet)
    children, plans = [], []
    for n, (d, share) in enumerate(zip(drafts, shares)):
        episode, starts, total = d["episode"], d["starts"], d["episode"]["total"]
        key = part_frames(starts, horizon, total, share, whole)

        def observation(f):
            return dict(frame=f, state=episode["states"][f], prompt_images=recording.images_at(episode, f))

        examples = []
        for start in starts:
            first, last = observation(start), observation(start + horizon)
            examples.append(
                dict(
                    frame=start,
                    state=first["state"],
                    head_image=first["prompt_images"]["cam_head"],
                    prompt_images=first["prompt_images"],
                    action_tensor=opening(episode) if start == 0 else episode["chunks"][start],
                    action_step_interval_inclusive=[start, start + horizon - 1],
                    result_frame=start + horizon,
                    result_state=last["state"],
                    result_prompt_images=last["prompt_images"],
                )
            )
        terminal = observation(total - 1)
        terminal["head_image"] = terminal["prompt_images"]["cam_head"]
        source_id = f"{root_name}/{d['name']}"
        identity = hashlib.sha256(
            (source_id + segments.file_sha(episode["log"] / "decisions.jsonl") + f"#part{n}").encode()
        ).hexdigest()
        children.append(
            dict(
                task=task,
                instruction=episode["instruction"],
                action_space="ee_delta",
                delta_frame="world",
                frequency=25,
                variant="own_episode_action_chunks_world_ee_delta_v1",
                source_file=source_id,
                sha256=identity,
                total_frames=total,
                examples=examples,
                terminal_observation=terminal,
                prediction_horizon=horizon,
                selected_action_starts=starts,
            )
        )
        plans.append(
            dict(
                source_id=source_id,
                source_sha256=identity,
                horizon=horizon,
                total_frames=total,
                starts=starts,
                rows_shown=len(starts) * horizon,
                rows_total=total - 1,
                opening_joined=d["joined"],
                interactions=[dict(r) for r in d["shown"]],
                ending_starts=d["ending"],
                key_frames={str(f): labels for f, labels in key.items()},
                images=len(key),
                image_budget=share,
                omit_end=not whole,
                note=note if n == 0 else prompts.NOTE_NEXT.format(n=n + 1, of=len(drafts)),
            )
        )
    output.mkdir(parents=True)
    (output / "self_reference.json").write_text(json.dumps(dict(schema=recording.COMPOSED, parts=children)))
    plan = dict(
        schema=recording.COMPOSED,
        method="self_shot_paper_v1",
        task=task,
        kind=chosen["kind"],
        shown_kind=chosen["kind"],
        horizon=horizon,
        source_id="+".join(p["source_id"] for p in plans),
        composition=[[name, ids] for name, ids in chosen["parts"]],
        starts=[[n, s] for n, p in enumerate(plans) for s in p["starts"]],
        rows_shown=sum(p["rows_shown"] for p in plans),
        interactions=listed,
        not_met=unmet,
        images=sum(p["images"] for p in plans),
        image_budget=budget,
        image_kinds=["uniform"],
        tempo=None,
        note=note,
        parts=plans,
        reference_file_sha256=segments.file_sha(output / "self_reference.json"),
        rule=dict(
            held_width=HELD_WIDTH,
            lift_m=HELD_LIFT,
            cloth_lift_m=CLOTH_LIFT,
            closed=segments.CLOSED,
            open=segments.OPEN,
            retreat_m=segments.RETREAT_M,
            settle=segments.SETTLE,
            ending_chunks=ENDING_CHUNKS,
            probation_misses=R,
        ),
    )
    plan["sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    (output / "plan.json").write_text(json.dumps(plan, indent=1))
    return plan


# the review
def record_of(root, experience, judgement=None):
    """Recover a reviewed episode, including any usable rows from an interrupted first chunk."""
    assessment = read(Path(root) / experience["episode"] / "learning" / "assessment.json")
    renderable = experience["renderable"] or bool(
        opening(recording.read_episode(Path(root) / experience["log"]))
    )
    return dict(
        episode=experience["episode"],
        episode_index=experience["episode_index"],
        log=str(Path(root) / experience["log"]),
        rows=assessment["interactions"],
        total=assessment["total"],
        instruction=assessment.get("instruction"),
        steps=assessment.get("steps") or {},
        complete=(judgement or experience["judgement"])["complete"],
        unmet=(judgement or experience["judgement"])["unmet"],
        renderable=renderable,
    )


def rejudge_earlier(work, root, earlier, carried, doc):
    """Refresh verdicts once if an earlier review used a different judge."""
    from .review import _call

    carried, now = dict(carried or {}), []
    for e in earlier:
        if JUDGE_VARIANT in (
            e["judgement"].get("judge_variant"),
            (carried.get(e["episode"]) or {}).get("judge_variant"),
        ):
            continue
        rows = read(Path(root) / e["episode"] / "learning" / "assessment.json")["interactions"]
        directory = Path(work) / "rejudge"
        directory.mkdir(parents=True, exist_ok=True)
        result = _call(
            directory,
            f"judge_episode_{e['episode']}",
            instructions=episode_instructions(rows),
            content=episode_judge_content(recording.read_episode(Path(root) / e["log"]), rows, doc),
            tool_name="report_final_scene",
            schema=judge_schema(),
        )
        carried[e["episode"]] = dict(
            requirements=result["requirements"],
            **verdict(result["requirements"]),
            judge_variant=JUDGE_VARIANT,
        )
        now.append(e["episode"])
    return carried, now


def with_steps(work, records, state):
    """Align each new episode once and attach shared step IDs before composing a reference."""
    state = state or dict(table=[], maps={})
    table, maps = list(state["table"]), dict(state["maps"])
    for r in records:
        if r["episode"] not in maps:
            maps[r["episode"]], table = align_steps(
                Path(work) / "align" / r["episode"], r.get("instruction"), table, r.get("steps") or {}
            )
    canon_rows(records, maps)
    return dict(table=table, maps=maps)


def canon_rows(records, maps):
    """Give every row that names a listed step 'canon', its id in the stream-wide table (no model call). Changes records."""
    for r in records:
        mapping = maps.get(r["episode"], {})
        r["rows"] = [dict(x, canon=mapping[x["step"]]) if x.get("step") in mapping else x for x in r["rows"]]
    return records


def learn(case, log, *, layout, episode_index, task, horizon, documentation):
    """Review one episode and persist the demonstration selected for its successor."""
    case, log = Path(case), Path(log)
    root, work = case.parent, case / "learning"
    finished = work / "experience.json"
    if finished.exists():
        return checked(finished)
    doc = documentation
    episode, rows = slice_episode(work, log, doc)  # Slice, and Judge of the interactions (first call)
    judgement = judge_episode(work, episode, rows, doc)  # Judge of the episode (second call)
    earlier = history.history(root, case.name)
    newest = dict(
        episode=case.name,
        episode_index=episode_index,
        log=str(log),
        rows=rows,
        total=episode["total"],
        instruction=episode["instruction"],
        steps=read(work / "assessment.json").get("steps") or {},
        complete=judgement["complete"],
        unmet=judgement["unmet"],
        renderable=bool(opening(episode)),
    )
    previous = earlier[-1] if earlier else {}
    rejudged, judged_now = rejudge_earlier(work, root, earlier, previous.get("rejudged"), doc)
    records = [record_of(root, e, rejudged.get(e["episode"])) for e in earlier] + [newest]
    step_table = with_steps(work, records, previous.get("step_table"))  # Compose matches steps by this table
    state, aside_before = previous.get("self_shot"), previous.get("set_aside", [])
    reference, plan_sha = previous.get("reference"), previous.get("reference_plan_sha256")
    if judged_now:  # the Judge changed: misses and set-aside episodes rested on the old verdicts, so selection starts again
        state, aside_before = None, []
    new, set_aside, info = revise(state, aside_before, records)
    if judged_now:
        info["restart"] = dict(
            reason="earlier episodes were judged again by the episode Judge in force",
            judge_variant=JUDGE_VARIANT,
            episodes=judged_now,
            previous_self_shot=previous.get("self_shot"),
            previous_set_aside=previous.get("set_aside", []),
        )
    if new is None:
        reference = plan_sha = None
    elif "built" not in new:  # a fresh candidate: render it once; it then stays byte-identical while in force
        target = work / "self_reference"
        plan = (
            recording.load(target)[1]
            if (target / "plan.json").exists()
            else build(task, records, new, target, horizon, root.name)
        )
        if plan:
            reference, plan_sha = str(target.relative_to(root)), plan["sha256"]
            new = dict(
                new,
                built=case.name,
                images=plan["images"],
                rows_shown=plan["rows_shown"],
                chunks=len(plan["starts"]),
            )
        else:  # more parts than the image budget can show: the self-shot in force stays, unless it was set aside
            info["decision"] = "the candidate exceeded the image budget"
            new = dict(state, misses=info["misses"]) if state and not info["probation_failed"] else None
            if new is None:
                reference = plan_sha = None
    result = seal(
        dict(
            episode=case.name,
            episode_index=episode_index,
            layout=layout,
            log=os.path.relpath(log, root),
            method="self_shot_paper_v1",
            review_version=REVIEW_VERSION,
            summary=history.summary(rows),
            renderable=newest["renderable"],
            judgement=judgement,
            revise=info,
            self_shot=new,
            set_aside=set_aside,
            step_table=step_table,
            rejudged=rejudged,
            reference=reference,
            reference_plan_sha256=plan_sha,
            reference_source="+".join(new["sources"]) if new else None,
            reference_kind=new["kind"] if new else None,
            demonstration_changed=plan_sha != previous.get("reference_plan_sha256"),
        )
    )
    write(finished, result)
    return result
