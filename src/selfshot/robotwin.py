"""RoboTwin 2.0 adapter for the RoboICL observation and action protocol.

A seed index selects the first expert-solvable randomized scene at or after
100000 * (index + 1). Reuse the scene seed to sample an unseen instruction.
The robot exposes RGB, proprioception and tracking feedback. Scoring stays
inside the simulator. Each row is solved from the observed joint state with
closed-loop IK, checked for continuity, then time-parameterized with TOPP.
The wrist conversion accounts for the difference between the ALOHA and ARX
end links so both tasks use the same grasp-center action representation.
"""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CAMERAS = {"cam_head": "head_camera", "cam_left_wrist": "left_camera", "cam_right_wrist": "right_camera"}
SIDES = ("left", "right")
WRIST_BACK_M = (
    0.145 - 0.12
)  # reported wrist point = RoboTwin end link moved this far back along the gripper axis
TASK_CONFIG = "demo_randomized_wide"
INSTRUCTION_TYPE = "unseen"
MAX_SEEDS_TRIED = 200
HOLD_POSITION_M, HOLD_ROTATION = (
    0.002,
    5e-5,
)  # an arm this close to its target (2 mm, about 0.02 rad) is not re-planned
IK_TOLERANCE = 1e-3
JOINT_LIMITS = [[-10.0, 10.0]] * 6  # aloha-agilex urdf: every arm joint is limited to +-10 rad, not periodic
STATE_KEYS = (
    "left_arm_joint_state",
    "left_ee_joint_state",
    "left_ee_pose",
    "right_arm_joint_state",
    "right_ee_joint_state",
    "right_ee_pose",
)


def rotation(q):
    w, x, y, z = (float(v) for v in q)
    s = 2.0 / (w * w + x * x + y * y + z * z)
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ]
    )


def shift(pose, distance):
    """The 7-number pose moved `distance` metres along its own +x axis; orientation unchanged."""
    pose = [float(v) for v in pose]
    position = np.asarray(pose[:3]) + rotation(pose[3:]) @ np.array([distance, 0.0, 0.0])
    return [float(v) for v in position] + pose[3:]


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def task_arguments(task, save):
    """The argument dictionary script/eval_policy.py builds for one task under the official randomized configuration."""
    import yaml
    from envs import CONFIGS_PATH

    args = yaml.safe_load(Path("task_config/demo_randomized.yml").read_text())
    args.update(task_name=task, task_config=TASK_CONFIG, ckpt_setting="roboicl", policy_name="RoboICL")
    embodiment = args["embodiment"]
    if len(embodiment) != 1:
        raise ValueError("expected the single dual-arm embodiment of the official configuration")
    types = yaml.safe_load(Path(CONFIGS_PATH, "_embodiment_config.yml").read_text())
    cameras = yaml.safe_load(Path(CONFIGS_PATH, "_camera_config.yml").read_text())
    robot_file = types[embodiment[0]]["file_path"]
    config = yaml.safe_load(Path(robot_file, "config.yml").read_text())
    # Only the camera module consults this overlay. The simulator source stays read-only.
    camera_module = importlib.import_module("envs.camera.camera")
    cameras["Wide_Head"] = dict(w=640, h=480, fovy=75)
    (save / "_camera_config.yml").write_text(yaml.safe_dump(cameras))
    camera_module.CONFIGS_PATH = str(save)
    args["camera"].update(head_camera_type="Wide_Head", wrist_camera_type="Large_D435")
    head = cameras["Wide_Head"]
    args.update(
        head_camera_h=head["h"],
        head_camera_w=head["w"],
        left_robot_file=robot_file,
        right_robot_file=robot_file,
        dual_arm_embodied=True,
        left_embodiment_config=config,
        right_embodiment_config=config,
        eval_mode=True,
        render_freq=0,
        eval_video_log=False,
        embodiment_name=str(embodiment[0]),
    )
    return args, (head["w"], head["h"])


def find_scene(env, args, start_seed, log):
    """First scene seed from start_seed on that the benchmark's expert solves (script/eval_policy.py, expert_check)."""
    from envs.utils.create_actor import UnStableError

    tried = []
    for seed in range(start_seed, start_seed + MAX_SEEDS_TRIED):
        try:
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
            info = env.play_once()
            env.close_env()
        except UnStableError:
            env.close_env()
            tried.append({"seed": seed, "outcome": "unstable"})
            continue
        except Exception as exc:  # the official loop skips any scene whose expert run raises
            env.close_env()
            tried.append({"seed": seed, "outcome": f"error:{type(exc).__name__}"})
            continue
        if env.plan_success and env.check_success():
            tried.append({"seed": seed, "outcome": "expert_solved"})
            log(f"scene seed {seed} (expert solved; {len(tried) - 1} earlier seeds skipped)")
            return seed, info, tried
        tried.append({"seed": seed, "outcome": "expert_failed"})
    raise RuntimeError(f"no expert-solvable scene within {MAX_SEEDS_TRIED} seeds of {start_seed}")


class Episode:
    """The parts of RoboDojo's evaluation environment that RoboICL's rollout uses, on a RoboTwin task."""

    num_envs = 1

    def __init__(self, env, instruction, save_dir):
        self.env, self.instruction, self.save_dir = env, instruction, str(save_dir)
        self.step_lim = int(env.step_lim)
        self.commanded = {}
        self.last_raw = None
        self.guard = self.guard_error = None

    def install_guard(self, limit_rad):
        """RoboICL's IK continuity guard, the unchanged module of its RoboDojo client, applied to RoboTwin's planner."""
        import importlib.util

        from roboicl.paths import ROBODOJO

        path = ROBODOJO / "src" / "eval_client" / "ik_continuity.py"
        spec = importlib.util.spec_from_file_location("roboicl_ik_continuity", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.guard = module.IKContinuityGuard(
            limit_rad, log_path=Path(self.save_dir) / "_ik_continuity.jsonl"
        )
        self.guard_error = module.IKContinuityError

    def joints(self, side):
        """The arm's measured joint angles. RoboTwin's own joint_action observation is the drive target, not the position."""
        robot = self.env.robot
        state = (
            robot.get_left_arm_real_jointState() if side == "left" else robot.get_right_arm_real_jointState()
        )
        return np.asarray(state[:6], dtype=float)

    def opening(self, side):
        """The measured finger opening, 0 at the closed end of the gripper's travel and 1 at the open end, as RoboDojo reports
        it (there a gripper closed on an object reads between the two). RoboTwin's own gripper observation is the last command."""
        robot = self.env.robot
        entity = robot.left_entity if side == "left" else robot.right_entity
        joint = (robot.left_gripper if side == "left" else robot.right_gripper)[0][0]
        low, high = robot.left_gripper_scale if side == "left" else robot.right_gripper_scale
        position = float(entity.get_qpos()[entity.get_active_joints().index(joint)])
        return float(np.clip((position - low) / (high - low), 0.0, 1.0))

    def get_obs(self):
        raw = self.last_raw = self.env.get_obs()
        state = {}
        for side in SIDES:
            state[f"{side}_arm_joint_state"] = self.joints(side).tolist()
            state[f"{side}_ee_joint_state"] = [self.opening(side)]
            state[f"{side}_ee_pose"] = shift(raw["endpose"][f"{side}_endpose"], -WRIST_BACK_M)
        vision = {
            name: {"color": np.ascontiguousarray(raw["observation"][source]["rgb"][:, :, :3], dtype=np.uint8)}
            for name, source in CAMERAS.items()
        }
        return {"vision": vision, "state": state, "instruction": self.instruction}

    def head_calibration(self, observation):
        camera = self.last_raw["observation"][CAMERAS["cam_head"]]
        head = {
            "intrinsic_matrix": np.asarray(camera["intrinsic_cv"], dtype=float)[:3, :3].tolist(),
            "camera_to_environment": np.asarray(camera["cam2world_gl"], dtype=float).tolist(),
            "shape": list(observation["vision"]["cam_head"]["color"].shape),
        }
        state = {key: plain(observation["state"][key]) for key in STATE_KEYS}
        return {
            "source": "TEST_RUNTIME",
            "head_reference": head,
            "initial_sample": {"step": 0, "state": state, "head": head},
            "camera_source": "Live SAPIEN camera: get_intrinsic_matrix and get_model_matrix (camera-to-world, "
            "OpenGL/USD camera axes); world frame of the RoboTwin scene",
        }

    def take_action(self, action):
        """One action row. With the guard on (RoboICL's default): solve both arms' joint targets from their current joints,
        reject the row before anything moves if a target has no solution or is discontinuous (IKContinuityError, as RoboDojo's
        client does), otherwise run the two joint trajectories with RoboTwin's own control loop. With the guard off: RoboTwin's
        take_action(..., 'ee') unchanged (its curobo planner)."""
        env = self.env
        if (
            "left_arm_joint_state" in action
        ):  # RoboICL's local safety hold: the observed joints and gripper commands
            row, joints = [], {}
            for side in SIDES:
                joints[side] = [float(v) for v in np.asarray(action[f"{side}_arm_joint_state"]).reshape(-1)]
                grip = float(np.asarray(action[f"{side}_ee_joint_state"]).reshape(-1)[0])
                row += joints[side] + [grip]
                self.commanded[side] = grip
            env.take_action(np.asarray(row, dtype=float), action_type="qpos")
            if self.guard is not None:
                self.guard.sync_joint_targets(joints)
            return
        targets, grips = {}, {}
        for side in SIDES:
            grips[side] = float(np.asarray(action[f"{side}_ee_joint_state"]).reshape(-1)[0])
            targets[side] = shift(np.asarray(action[f"{side}_ee_pose"], dtype=float).tolist(), WRIST_BACK_M)
        if self.guard is None:
            self.commanded.update(grips)
            env.take_action(
                np.asarray(
                    targets["left"] + [grips["left"]] + targets["right"] + [grips["right"]], dtype=float
                ),
                action_type="ee",
            )
            return
        results, candidates = {}, {}
        for side in SIDES:
            current = self.joints(side)
            here = np.asarray(env.get_arm_pose(side), dtype=float)
            there = np.asarray(targets[side], dtype=float)
            turned = 1.0 - abs(float(np.dot(here[3:], there[3:])))
            if float(np.linalg.norm(here[:3] - there[:3])) < HOLD_POSITION_M and turned < HOLD_ROTATION:
                results[side] = None  # the arm is already at this target: nothing to solve, it holds
                candidates[side] = {
                    "status": "Success",
                    "current": current,
                    "target": current,
                    "joint_limits": JOINT_LIMITS,
                    "periodic": False,
                }
                continue
            results[side] = self.solve(side, there, current)
            solved = results[side]["status"] == "Success"
            candidates[side] = {
                "status": results[side]["status"],
                "current": current,
                "target": results[side]["joints"] if solved else current,
                "joint_limits": JOINT_LIMITS,
                "periodic": False,
            }
            if solved and results[side]["position"] is None:
                results[side] = None
        attempted = int(env.take_action_cnt) + 1
        try:
            checks = self.guard.check(candidates)
        except self.guard_error as exc:
            self.guard.record(attempted, exc.checks, False)
            raise
        self.guard.commit(checks)
        self.guard.record(attempted, checks, True)
        self.commanded.update(grips)
        self._execute(results, grips)

    def solve(self, side, target, current):
        """Joint target for one arm: inverse kinematics started at the arm's current joints (the pinocchio model of RoboTwin's own
        mplib planner, closed-loop IK, other joints fixed), so the answer is the configuration next to the current one; then the
        time parameterisation RoboTwin uses for joint actions. RoboTwin's pose planner (curobo) is not used here: for a 3 cm
        target it returns configurations 0.4-0.5 rad away from the current one."""
        import mplib

        robot = self.env.robot
        wrapper = robot.left_mplib_planner if side == "left" else robot.right_mplib_planner
        planner = wrapper.planner
        entity = robot.left_entity if side == "left" else robot.right_entity
        names = [joint.get_name() for joint in entity.get_active_joints()]
        arm = [
            names.index(name)
            for name in (robot.left_arm_joints_name if side == "left" else robot.right_arm_joints_name)
        ]
        qpos = np.asarray(entity.get_qpos(), dtype=float)
        mask = np.ones(len(qpos), dtype=bool)
        mask[arm] = False
        link = robot._trans_from_gripper_to_endlink(
            list(target), arm_tag=side
        )  # end-link pose in the world frame
        goal = planner.robot.get_base_pose().inv() * mplib.Pose(
            np.asarray(link.p, dtype=float), np.asarray(link.q, dtype=float)
        )
        index = planner.link_name_2_idx[planner.move_group]
        solution, converged, _ = planner.pinocchio_model.compute_IK_CLIK(index, goal, qpos, mask)
        if not converged:
            return {"status": "Fail"}
        # the solver's own flag is not enough: accept the answer only if its forward kinematics is the requested pose
        # (mplib's criterion: position error norm + quaternion error norm below IK_TOLERANCE)
        planner.pinocchio_model.compute_forward_kinematics(solution)
        if float(goal.distance(planner.pinocchio_model.get_link_pose(index))) > IK_TOLERANCE:
            return {"status": "Fail"}
        joints = np.asarray(solution, dtype=float)[arm]
        if float(np.abs(joints - current).max()) < 1e-5:
            return {"status": "Success", "joints": joints, "position": None}
        try:
            _, position, velocity, _, _ = wrapper.TOPP(np.vstack((current, joints)), 1 / 250, verbose=False)
        except Exception:
            return {"status": "Fail"}
        if position.shape[0] == 0:
            return {"status": "Success", "joints": joints, "position": None}
        return {"status": "Success", "joints": joints, "position": position, "velocity": velocity}

    def _execute(self, results, grips):
        """The control loop of RoboTwin's take_action (action_type 'ee') for two already planned arms."""
        env = self.env
        if env.take_action_cnt == env.step_lim or env.eval_success:
            return
        if env.eval_video_path is not None:
            env.eval_video_ffmpeg.stdin.write(env.now_obs["observation"]["head_camera"]["rgb"].tobytes())
        env.take_action_cnt += 1
        env._update_render()
        count = {
            side: (results[side]["position"].shape[0] if results[side] is not None else 50) for side in SIDES
        }
        now = {"left": env.robot.get_left_gripper_val(), "right": env.robot.get_right_gripper_val()}
        path = {side: np.linspace(now[side], grips[side], count[side] + 1)[1:] for side in SIDES}
        done = {"left": 0, "right": 0}
        while done["left"] < count["left"] or done["right"] < count["right"]:
            for side, other in (("left", "right"), ("right", "left")):
                if done[side] < count[side] and done[side] / count[side] <= done[other] / count[other]:
                    if results[side] is not None:
                        env.robot.set_arm_joints(
                            results[side]["position"][done[side]], results[side]["velocity"][done[side]], side
                        )
                    env.robot.set_gripper(path[side][done[side]], side)
                    done[side] += 1
            env.scene.step()
            env._update_render()
            if env.check_success():
                env.eval_success = True
                env.get_obs()
                if env.eval_video_path is not None:
                    env.eval_video_ffmpeg.stdin.write(
                        env.now_obs["observation"]["head_camera"]["rgb"].tobytes()
                    )
                return
        env._update_render()

    def is_episode_end(self):
        return self.env.take_action_cnt >= self.env.step_lim or bool(self.env.eval_success)


def ready_observation(episode):
    for _ in range(31):
        observation = episode.get_obs()
        if all(float(np.ptp(view["color"])) > 0 for view in observation["vision"].values()):
            return observation
    raise RuntimeError("camera capture remained blank after 30 retries")


def rpc_timeout_s(config):
    attempts = int(config.get("max_transport_attempts", 1))
    delay = sum(max(min(2 ** (a - 1), 8), 60.0) for a in range(1, attempts))
    return (int(config.get("max_action_corrections", 0)) + 1) * (
        attempts * (int(config.get("request_timeout_s", 600)) + 2) + delay
    ) + 60


def rollout(episode, client, config, log):
    """roboicl.rollout.eval_one_episode on a RoboTwin episode, including its IK continuity guard."""
    from roboicl.policy.action_feedback import TrackingGuard, tracking_receipt

    if config.get("ik_continuity_guard"):
        episode.install_guard(config.get("max_joint_increment_rad", 0.15))
    if hasattr(client, "_client"):
        client._client.config.request_timeout_s = rpc_timeout_s(config)
    client.call(func_name="reset")
    step = turns = 0
    observation = ready_observation(episode)
    observation["astra_meta"] = {"step": step, "max_episode_steps": episode.step_lim}
    if config.get("include_head_calibration"):
        observation["astra_meta"]["head_calibration_context"] = episode.head_calibration(observation)
    client.call(func_name="update_obs", obs=observation)
    while not episode.is_episode_end():
        actions = client.call(func_name="get_action")
        turns += 1
        tracking = TrackingGuard() if os.environ.get("ASTRA_TRACKING_GUARD", "1") == "1" else None
        for index, action in enumerate(actions):
            if episode.is_episode_end():
                break
            if episode.guard is None:
                episode.take_action(action)
            else:
                try:
                    episode.take_action(action)
                except episode.guard_error as exc:
                    # The rejected row consumed no simulator step: the policy commits a zero-step receipt and replans.
                    event = dict(exc.event, action_index=index, discarded_commands=len(actions) - index)
                    client.call(func_name="notify_action_rejection", obs={"step": step, "event": event})
                    break
            step += 1
            observation = ready_observation(episode)
            observation["astra_meta"] = {
                "step": step,
                "max_episode_steps": episode.step_lim,
                "executed_action": {k: np.asarray(v).tolist() for k, v in action.items()},
            }
            interrupted = tracking is not None and tracking.observe(
                tracking_receipt(action, observation["state"])
            )
            if interrupted and index + 1 < len(actions):
                observation["astra_meta"]["controller_event"] = {
                    "type": "chunk_interrupted_tracking_error",
                    "discarded_commands": len(actions) - index - 1,
                    "reason": "Two consecutive large arm target residuals; reobserve and replan.",
                }
            client.call(func_name="update_obs", obs=observation)
            if interrupted:
                break
        log(f"turn {turns}: step {step}/{episode.step_lim} success={bool(episode.env.eval_success)}")
    client.call(func_name="finalize")
    return step, turns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument(
        "--seed-index",
        required=True,
        type=int,
        help="RoboTwin evaluation seed k: scenes start at 100000 * (1 + k)",
    )
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--harness", type=Path)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="no policy server: scripted motions, checks the EE frame round trip",
    )
    a = parser.parse_args()
    if not a.task.isidentifier() or not a.run_id.isidentifier() or a.seed_index < 0:
        parser.error("Invalid task, run identifier or seed index")
    if not a.smoke and (a.port is None or a.harness is None):
        parser.error("A live rollout needs --port and --harness")
    root = Path.cwd()
    if not (root / "envs" / "_base_task.py").is_file():
        raise SystemExit("run from the RoboTwin checkout")
    sys.path[:0] = [str(root), str(root / "description" / "utils")]
    save = a.results_root.expanduser().resolve() / "eval_result" / "RoboTwin" / a.task / a.run_id
    save.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def log(text):
        print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)

    args, (width, height) = task_arguments(a.task, save)
    module = importlib.import_module(f"envs.{a.task}")
    env = getattr(module, a.task)()
    start_seed = 100000 * (1 + a.seed_index)
    seed, info, tried = find_scene(env, args, start_seed, log)
    from generate_episode_instructions import generate_episode_descriptions

    choices = generate_episode_descriptions(a.task, [info["info"]], 1)[0][INSTRUCTION_TYPE]
    instruction = str(choices[int(np.random.default_rng(seed).integers(len(choices)))])
    video = None
    if shutil.which("ffmpeg"):
        args.update(eval_video_log=True, eval_video_save_dir=save)
    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
    env.set_instruction(instruction=instruction)
    if env.eval_video_path is not None:
        video = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{width}x{height}",
                "-framerate",
                "10",
                "-i",
                "-",
                "-pix_fmt",
                "yuv420p",
                "-vcodec",
                "libx264",
                "-crf",
                "23",
                str(save / "episode.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
        env._set_eval_video_ffmpeg(video)
    episode = Episode(env, instruction, save)
    scene = {
        "benchmark": "RoboTwin 2.0",
        "task": a.task,
        "task_config": TASK_CONFIG,
        "seed_index": a.seed_index,
        "start_seed": start_seed,
        "scene_seed": seed,
        "seeds_tried": tried,
        "instruction": instruction,
        "instruction_type": INSTRUCTION_TYPE,
        "step_limit": episode.step_lim,
        "embodiment": args["embodiment_name"],
        "domain_randomization": args["domain_randomization"],
        "wrist_back_m": WRIST_BACK_M,
    }
    (save / "_scene.json").write_text(json.dumps(scene, indent=2))
    log(f"instruction: {instruction} | step limit {episode.step_lim}")

    client = None
    failure = None
    steps = turns = 0
    try:
        if a.smoke:
            steps = smoke(episode, save, log)
        else:
            from roboicl.paths import XPOLICYLAB

            sys.path.append(str(XPOLICYLAB))  # after RoboTwin's own packages
            from client_server.ws.model_client import WsModelClient

            config = json.loads(a.harness.read_text())
            client = WsModelClient(
                url=f"ws://{a.host}:{a.port}",
                evaluation_id=a.run_id,
                trial_id=f"{a.task}-{a.run_id}",
                action_case_id=f"{a.task}_case",
                repeat_index=None,
                ws_ping_interval_s=20.0,
                ws_ping_timeout_s=20.0,
            )
            steps, turns = rollout(episode, client, config, log)
    except BaseException as exc:
        # no raw exception text from the policy side: providers can echo sensitive input
        failure = {
            "classification": "policy_or_client_failure",
            "exception_type": type(exc).__name__,
            "executed_steps": int(env.take_action_cnt),
            "official_score": None,
        }
        log(f"Rollout interrupted ({type(exc).__name__})")
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
    success = bool(env.eval_success)
    if video is not None:
        try:
            env._del_eval_video_ffmpeg()
        except Exception:
            pass
    try:
        env.close_env()
    except Exception:
        pass
    if failure is not None:
        (save / "_infrastructure_failure.json").write_text(json.dumps(failure, indent=2))
        log("episode interrupted; no score written")
        return 1
    if a.smoke:
        log(f"Scripted motion check finished after {int(env.take_action_cnt)} steps")
        return 0
    result = {
        "benchmark": "RoboTwin 2.0",
        "task": a.task,
        "task_config": TASK_CONFIG,
        "details": {
            str(a.seed_index): {
                "layout_id": a.seed_index,
                "score": 1.0 if success else 0.0,
                "success": success,
                "executed_steps": int(env.take_action_cnt),
                "step_limit": episode.step_lim,
                "scene_seed": seed,
                "instruction": instruction,
                "turns": turns,
            }
        },
        "wall_seconds": round(time.time() - started, 1),
    }
    (save / "_result.json").write_text(json.dumps(result, indent=2))
    log(f"result: success={success} steps={int(env.take_action_cnt)}/{episode.step_lim}")
    return 0


def smoke(episode, save, log):
    """No model: hold, then move each wrist point by known world offsets and compare with what is observed afterwards."""
    from PIL import Image

    rows = []
    observation = ready_observation(episode)
    for name, view in observation["vision"].items():
        Image.fromarray(view["color"]).save(save / f"smoke_step0_{name}.jpg")
    calibration = episode.head_calibration(observation)
    (save / "smoke_calibration.json").write_text(json.dumps(calibration, indent=2))

    episode.install_guard(0.8)

    def turn(q, rotvec):
        angle = float(np.linalg.norm(rotvec))
        if angle < 1e-12:
            return list(q)
        axis = np.asarray(rotvec) / angle
        d = np.r_[np.cos(angle / 2), axis * np.sin(angle / 2)]
        aw, ax, ay, az = d
        bw, bx, by, bz = q
        return [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]

    def command(deltas, grips, rot=(0.0, 0.0, 0.0), label=""):
        before = episode.get_obs()["state"]
        action = {}
        for side in SIDES:
            pose = list(before[f"{side}_ee_pose"])
            target = [pose[i] + deltas[side][i] for i in range(3)] + turn(pose[3:], rot)
            action[f"{side}_ee_pose"] = np.asarray(target, dtype=np.float32)
            action[f"{side}_ee_joint_state"] = np.asarray([grips[side]], dtype=np.float32)
        t = time.time()
        row = {"label": label, "rot": list(rot)}
        try:
            episode.take_action(action)
            row["accepted"] = True
        except Exception as exc:
            if episode.guard_error is None or not isinstance(exc, episode.guard_error):
                raise
            row["accepted"] = False
            row["violations"] = exc.event["violations"]
        after = episode.get_obs()["state"]
        row["seconds"] = round(time.time() - t, 3)
        row["count"] = int(episode.env.take_action_cnt)
        for side in SIDES:
            moved = np.asarray(after[f"{side}_ee_pose"][:3]) - np.asarray(before[f"{side}_ee_pose"][:3])
            dj = np.abs(
                np.asarray(after[f"{side}_arm_joint_state"]) - np.asarray(before[f"{side}_arm_joint_state"])
            ).max()
            row[side] = {
                "commanded_delta": deltas[side],
                "observed_delta": [round(float(v), 4) for v in moved],
                "residual_m": round(float(np.linalg.norm(moved - np.asarray(deltas[side]))), 4),
                "quat_change": round(
                    float(
                        np.abs(
                            np.asarray(after[f"{side}_ee_pose"][3:])
                            - np.asarray(before[f"{side}_ee_pose"][3:])
                        ).max()
                    ),
                    4,
                ),
                "max_joint_change_rad": round(float(dj), 4),
            }
        rows.append(row)
        log(json.dumps(row))

    zero = [0.0, 0.0, 0.0]

    def both(v):
        return {"left": v, "right": v}

    open_ = both(1.0)
    command(both(zero), open_, label="hold")
    for axis in range(3):
        for sign in (1.0, -1.0):
            delta = [0.0, 0.0, 0.0]
            delta[axis] = 0.03 * sign
            command(both(delta), open_, label="translate")
    for axis in range(3):
        for sign in (1.0, -1.0):
            rot = [0.0, 0.0, 0.0]
            rot[axis] = 0.15 * sign
            command(both(zero), open_, rot=tuple(rot), label="rotate")
    for k in range(6):
        command(both([0.0, 0.03, -0.01]), open_, label="reach forward-down")
    for axis in range(3):
        for sign in (1.0, -1.0):
            delta = [0.0, 0.0, 0.0]
            delta[axis] = 0.03 * sign
            command(both(delta), open_, label="translate (extended)")
    for axis in range(3):
        rot = [0.0, 0.0, 0.0]
        rot[axis] = 0.15
        command(both([0.02, 0.0, 0.0]), open_, rot=tuple(rot), label="translate+rotate")
    command(both([0.0, 0.0, 0.6]), open_, label="far target (expect rejection)")
    command({"left": [0.0, -0.03, 0.0], "right": zero}, open_, label="left only")
    command({"left": [0.0, -0.03, 0.0], "right": zero}, open_, label="left only 2")
    command(both([0.0, -0.03, 0.0]), open_, label="both back")
    command({"left": zero, "right": [0.0, 0.03, 0.0]}, open_, label="right only")
    command(both(zero), open_, label="hold")
    command(both(zero), both(0.0), label="close grippers")
    command(both(zero), both(0.5), label="half open")
    log("opening after commanding 0.5: " + json.dumps([episode.opening(side) for side in SIDES]))
    command(both(zero), both(1.0), label="open")
    log("opening after commanding 1.0: " + json.dumps([episode.opening(side) for side in SIDES]))
    final = ready_observation(episode)
    for name, view in final["vision"].items():
        Image.fromarray(view["color"]).save(save / f"smoke_final_{name}.jpg")
    (save / "smoke_rows.json").write_text(
        json.dumps(
            {"rows": rows, "state_step0": plain(observation["state"]), "state_final": plain(final["state"])},
            indent=2,
        )
    )
    return int(episode.env.take_action_cnt)


if __name__ == "__main__":
    raise SystemExit(main())
