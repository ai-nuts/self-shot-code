"""Benchmark-specific contracts. The policy and simulator can use different Python environments."""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .storage import read

SOURCE = Path(__file__).resolve().parents[1]


def require(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def checkout(name):
    if not os.environ.get(name):
        raise ValueError(f"Set {name} to the local checkout")
    return require(Path(os.environ[name]).expanduser().resolve())


def connect():
    """Resolve one upstream installation before importing its policy."""
    root = checkout("ROBOICL_ROOT")
    require(root / "roboicl/policy/dialogue_policy.py")
    require(root / "third_party/XPolicyLab/client_server/ws/model_server.py")
    sys.path.insert(0, str(root))
    from roboicl.paths import CODE

    if CODE.resolve() != root:
        raise ValueError("RoboICL import conflicts with ROBOICL_ROOT")
    return root


@dataclass
class Setup:
    benchmark: str
    root: Path
    interpreter: Path
    task: str
    config: dict
    data: Path | None = None
    expert: Path | None = None
    doc: Path | None = None

    def client(self, args, layout, run, port):
        """Use a fresh simulator for every layout, with no provider credentials."""
        from roboicl.paths import CODE, python_paths

        common = ["--task", self.task, "--results-root", str(run), "--port", str(port)]
        if self.benchmark == "RoboDojo":
            command = [
                str(self.interpreter),
                "-u",
                "-m",
                "roboicl.robodojo",
                *common,
                "--seed",
                str(args.seed),
                "--layout",
                str(layout),
                "--data-root",
                str(self.data),
                "--enable_cameras",
                "--headless",
                "--kit_args",
                "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera",
            ]
            paths = python_paths("sim")
            if args.smoke:
                command.append("--capture-only")
        else:
            command = [
                str(self.interpreter),
                "-u",
                str(Path(__file__).with_name("robotwin.py")),
                *common,
                "--seed-index",
                str(layout),
                "--run-id",
                "episode",
                "--harness",
                str(run / "harness.json"),
            ]
            # Loading the script directly keeps the policy environment's packages
            # out of the simulator when their Python versions differ.
            paths = [str(CODE)]
            if args.smoke:
                command.append("--smoke")
        return command, paths

    def result(self, run):
        paths = list((run / "eval_result" / self.benchmark / self.task).rglob("episode/_result.json"))
        if len(paths) != 1:
            raise RuntimeError("Expected exactly one native result. Inspect simulator.log")
        return read(paths[0])

    def probe(self, run):
        if self.benchmark == "RoboDojo":
            captures = read(run / "capture/capture_probe.json")
            frames = [x for x in captures if x["route"] == "observation"]
            if len({x["camera"] for x in frames if x["max"] > 0}) < 3:
                raise RuntimeError("Camera check did not return three nonempty views")
            return {"camera_frames": len(frames)}
        recording = run / "eval_result" / self.benchmark / self.task / "episode/smoke_rows.json"
        rows = read(recording)["rows"]
        accepted = sum(row["accepted"] for row in rows)
        if not accepted:
            raise RuntimeError("No scripted motion was accepted")
        return {"motion_rows": len(rows), "accepted": accepted}


def setup(args, layouts, root):
    """Check the exact layouts and verified expert bundle before any paid calls."""
    from roboicl import run
    from roboicl.config import layout_path, load_profile, task_names
    from roboicl.paths import data_root

    profile_name = "one_shot_j12_b12" if args.shots else "zero_shot_b25"
    profile = load_profile(root / f"configs/protocols/{profile_name}.json")
    if args.reference_setting:
        profile["reference_setting"] = str(require(args.reference_setting.expanduser().resolve()))
    variable = "ROBOICL_SIM_PYTHON" if args.benchmark == "robodojo" else "ROBOTWIN_PYTHON"
    executable = run.python_path(os.environ.get(variable, sys.executable))
    if args.benchmark == "robodojo":
        if args.task not in task_names():
            raise ValueError("Unknown RoboDojo task. See the task JSON files in RoboICL.")
        data = data_root()
        _, native, config, reference, first = run.check(
            args.task,
            args.shots,
            args.seed,
            layouts[0],
            "standard",
            data_root=data,
            sim_python=executable,
            policy_python=sys.executable,
            profile=profile,
            reference=args.reference,
        )
        report = run.asset_preflight(data, first)
        for layout in layouts[1:]:
            path = require(layout_path(data, args.task, args.seed, layout, "standard"))
            if report["scope"] == "explicit-files":
                run.asset_preflight(data, path)
        info = Setup(
            "RoboDojo",
            root,
            executable,
            native,
            config,
            data,
            reference if args.shots else None,
            root / f"configs/tasks/{args.task}.json",
        )
    else:
        twin = checkout("ROBOTWIN_ROOT")
        for name in (
            "envs/_base_task.py",
            f"envs/{args.task}.py",
            "task_config/demo_randomized.yml",
            "assets/embodiments",
            "assets/objects",
            "assets/background_texture",
        ):
            require(twin / name)
        require(root / "third_party/RoboDojo/src/eval_client/ik_continuity.py")
        config = read(root / "configs/shared_harness.json")
        config.update(profile["harness_overrides"])
        config.update(
            predict_horizon=10,
            execute_horizon=10,
            max_joint_increment_rad=0.8,
            official_task_documentation_version="",
            official_task_documentation_source="",
            official_task_prompt="",
            reference_instruction_aliases=[],
        )
        info = Setup("RoboTwin", twin, executable, args.task, config)

    config.update(
        reasoning_effort=args.effort,
        train_result_observations=True,
        request_timeout_s=900,
        max_transport_attempts=1,
    )
    return info
