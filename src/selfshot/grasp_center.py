"""Grasp-center frame: the model reads and commands the point between the fingertips, not the wrist link.

RoboICL's EE pose is link6, the wrist ("EE means link6, not fingertip/TCP"); the expert demonstrations store the same link, so
TRAIN and LIVE agree, but a commanded rotation turns about the wrist and swings the fingertips. RoboDojo's own robot
configuration (Assets/Robots/x5/robot_config.yml: ee_link link6, gripper_bias 0.145) puts the grasp center 0.145 m from link6
along link6's local +x axis (X5A.urdf: the finger joints sit at x = 0.0866 m and slide along +-y). The offset is a fixed
property of the robot, not of a task, layout or object.

With the component on, every pose the model sees (LIVE observations and receipts, TRAIN observations, actions and receipts) is
the grasp center, and every action row it writes moves the grasp center: a rotation turns the gripper about that point and leaves
its position where it is. Nothing else changes. The simulator still receives link6 targets, and RoboICL's own per-step bounds,
IK and tracking guard still act on link6: the model's rows are converted to link6 rows before RoboICL validates them.

  LIVE in    update_obs: observed state, the executed command echoed by the simulator and the calibration sample -> grasp center
  LIVE out   _convert_tensor: grasp-center rows -> link6 rows -> RoboICL validation -> link6 commands for the simulator
  TRAIN      RoboICL renders and verifies the expert reference in link6 against its source recording, unchanged; the rendered
             text is then rewritten (center_messages). A reference built from the policy's own grasp-center episodes is
             already in this frame and is rendered with _convert_tensor returning grasp-center commands.
"""

import json
from copy import deepcopy

import numpy as np

OFFSET_M = 0.145  # Assets/Robots/x5/robot_config.yml: gripper_bias
OFFSET = np.array([OFFSET_M, 0.0, 0.0])  # in link6 axes
SIDES = ("left", "right")
DECIMALS = 6
OLD_FRAME = "EE means link6, not fingertip/TCP. "
NEW_FRAME = (
    "EE means the grasp center: the point midway between the fingertips, 0.145 m in front of the wrist link (link6) along "
    "the gripper axis. It is not the wrist. Every EE pose in TRAIN and LIVE is this point, and every action row moves this "
    "point: a rotation turns the gripper about the grasp center and leaves its position unchanged. "
)
OLD_BOUND = "rad. "
NEW_BOUND = (
    "rad. These bounds are checked on the wrist link, which a rotation by angle a also moves by up to 0.145*a m; that "
    "motion counts toward the translation bound. "
)
WRIST_NOTE = " (checked on the wrist link after converting from the grasp center: a rotation by angle a moves the wrist by up to 0.145*a m)"


def matrix(q):
    w, x, y, z = (float(v) for v in q)
    n = w * w + x * x + y * y + z * z
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ]
    )


def shift(pose, sign):
    """A 7-number pose [x,y,z,w,qx,qy,qz] moved along its own +x axis by sign * OFFSET_M; the orientation is kept as given."""
    pose = [float(v) for v in pose]
    position = np.asarray(pose[:3]) + sign * matrix(pose[3:]) @ OFFSET
    return [round(float(v), DECIMALS) for v in position] + pose[3:]


def is_pose(value):
    try:
        return len(value) == 7 and bool(np.isfinite(np.asarray(value, dtype=float)).all())
    except (TypeError, ValueError):
        return False


def convert_poses(record, sign):
    """A shallow copy of a state or command dict with both EE poses shifted; a missing or non-pose EE entry is kept as it is."""
    out = dict(record)
    for key in ("left_ee_pose", "right_ee_pose"):
        if key in out and is_pose(out[key]):
            out[key] = shift(out[key], sign)
    return out


def to_center(record):
    return convert_poses(record, +1)


def to_link(record):
    return convert_poses(record, -1)


def _advance(q, rotvec):
    """RoboICL's world-frame increment (astra_policy.validate_actions): q_next = exp(rotvec) * q."""
    angle = float(np.linalg.norm(rotvec))
    dq = np.r_[np.cos(angle / 2), np.asarray(rotvec) * (np.sin(angle / 2) / angle if angle > 1e-10 else 0.5)]
    aw, ax, ay, az = dq
    bw, bx, by, bz = q
    out = np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )
    return out / np.linalg.norm(out)


def well_formed(rows):
    return (
        isinstance(rows, list)
        and bool(rows)
        and all(
            isinstance(r, list)
            and len(r) == 14
            and all(type(v) in (int, float) and np.isfinite(v) for v in r)
            for r in rows
        )
    )


def convert_rows(rows, state, sign):
    """ee_delta rows for one point of the gripper rewritten as rows for the other, from the pose that point has in state.

    sign +1: rows and state are link6, result moves the grasp center. sign -1: rows and state are the grasp center, result
    moves link6. Rotation increments and gripper targets are the same for both points; only the translation of a row changes,
    by the displacement of the offset vector under that row's rotation."""
    out = [list(map(float, row)) for row in rows]
    for column, side in ((0, "left"), (7, "right")):
        pose = np.asarray(state[f"{side}_ee_pose"], dtype=float)
        q = pose[3:] / np.linalg.norm(pose[3:])
        arm = matrix(q) @ OFFSET
        for row in out:
            q = _advance(q, row[column + 3 : column + 6])
            new_arm = matrix(q) @ OFFSET
            for axis in range(3):
                row[column + axis] = round(
                    row[column + axis] + sign * float(new_arm[axis] - arm[axis]), DECIMALS
                )
            arm = new_arm
    return out


def command_to_center(command):
    """One validated RoboICL command (numpy values) with its EE poses moved to the grasp center."""
    out = dict(command)
    for side in SIDES:
        key = f"{side}_ee_pose"
        if key in out and is_pose(out[key]):
            out[key] = np.asarray(shift(out[key], +1), dtype=np.float32)
    return out


def center_messages(messages):
    """RoboICL's rendered TRAIN items (link6) rewritten for the grasp center. Returns (messages, counts).

    Observations: robot_state. Action calls: the tensor, from the chunk's own start observation. Receipts: the last command, the
    result state and the tracking residual between them. LIVE items, images, calibration and labels are left as they are; the
    command-ledger hash in a TRAIN receipt is an opaque digest of the recorded link6 commands and stays."""
    from roboicl.policy.action_feedback import tracking_receipt

    out, state, counts = [], None, dict(observations=0, calls=0, receipts=0)
    for item in messages:
        item = deepcopy(item)
        if item.get("role") == "user":
            for part in item.get("content", []):
                if part.get("type") != "input_text" or not part["text"].startswith(
                    '{"source": "TRAIN", "observation_step"'
                ):
                    continue
                value = json.loads(part["text"])
                state = value["robot_state"]
                value["robot_state"] = to_center(state)
                part["text"] = json.dumps(value, ensure_ascii=False)
                counts["observations"] += 1
        elif item.get("type") == "function_call" and str(item.get("call_id", "")).startswith("train_"):
            if state is None:
                raise ValueError("TRAIN action without a preceding TRAIN observation")
            arguments = json.loads(item["arguments"])
            arguments["actions"] = convert_rows(arguments["actions"], state, +1)
            item["arguments"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
            counts["calls"] += 1
        elif item.get("type") == "function_call_output" and str(item.get("call_id", "")).startswith("train_"):
            receipt = json.loads(item["output"])
            command, result = to_center(receipt["last_submitted_command"]), to_center(receipt["result_state"])
            receipt.update(
                last_submitted_command=command,
                result_state=result,
                latest_tracking=tracking_receipt(command, result),
            )
            item["output"] = json.dumps(receipt, ensure_ascii=False)
            counts["receipts"] += 1
        out.append(item)
    return out, counts


def prompt(text):
    """The system prompt with the EE sentence and the bound sentence rewritten; raises if RoboICL's wording changed."""
    if text.count(OLD_FRAME) != 1:
        raise ValueError("RoboICL EE frame sentence not found exactly once")
    head, tail = text.split("Per step, translation norm <= ", 1)
    if "rotation norm <= " not in tail.split(OLD_BOUND, 1)[0]:
        raise ValueError("RoboICL ee_delta bound sentence not found")
    tail = tail.replace(OLD_BOUND, NEW_BOUND, 1)
    return (head + "Per step, translation norm <= " + tail).replace(OLD_FRAME, NEW_FRAME)
