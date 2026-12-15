"""Evaluate Self-Shot or a fixed RoboICL baseline on an ordered layout stream."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import fmean

from . import benchmarks, cli
from .recording import load
from .review import endpoint
from .rollout import recording, rollout
from .storage import checked, read, seal, write


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", choices=("robodojo", "robotwin"), default="robodojo")
    p.add_argument("--task", required=True, help="Native task name")
    p.add_argument("--method", choices=("self-shot", "roboicl"), default="self-shot")
    p.add_argument(
        "--shots", type=int, choices=(0, 1), default=0, help="Expert examples in the RoboICL baseline"
    )
    p.add_argument("--reference", type=Path, help="Override RoboICL's verified one-shot bundle directory")
    p.add_argument(
        "--reference-setting", type=Path, help="Optional RoboICL manifest for a custom one-shot reference"
    )
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--start-layout", type=int, default=0, help="First layout ID or RoboTwin seed index")
    p.add_argument("--seed", type=int, default=0, help="RoboDojo layout seed")
    p.add_argument("--model", default=os.getenv("SELFSHOT_MODEL", "gpt-6.2-astra"))
    p.add_argument(
        "--effort", default=os.getenv("SELFSHOT_EFFORT", "medium"), choices=("low", "medium", "high", "xhigh")
    )
    p.add_argument("--output", type=Path, help="Directory dedicated to this stream")
    p.add_argument("--timeout", type=int, default=14400, help="Simulator timeout per layout (seconds)")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--check", action="store_true", help="Validate configuration and data without launching the simulator"
    )
    modes.add_argument("--smoke", action="store_true", help="Probe one scene without model calls or scoring")
    args = p.parse_args(argv)
    if not args.task.isidentifier() or args.task.startswith("_"):
        p.error("Expected a task identifier")
    if min(args.seed, args.start_layout) < 0 or not 1 <= args.episodes <= 999999 or args.timeout < 1:
        p.error("Check seed, layout, episode count and timeout")
    if args.benchmark == "robotwin" and args.seed:
        p.error("Use --start-layout to select the RoboTwin seed index")
    if args.shots and (args.benchmark != "robodojo" or args.method != "roboicl"):
        p.error("Expert bundles require --benchmark robodojo --method roboicl")
    if (args.reference or args.reference_setting) and not args.shots:
        p.error("Reference settings require --shots 1")
    if args.smoke and args.episodes != 1:
        p.error("--smoke probes exactly one layout")
    if not args.check and not args.output:
        p.error("Specify a dedicated --output directory")
    return args


def score(result, layout):
    """Reject partial infrastructure failures and mismatched native reports."""
    details = list(result.get("details", {}).values())
    if result.get("policy_error") or len(details) != 1 or details[0].get("layout_id") != layout:
        raise ValueError("Expected one scored episode for the requested layout without a policy error")
    row = details[0]
    if row.get("policy_error") or row.get("score_kind") == "interrupted_current_state":
        raise ValueError("Policy interruption cannot count as a completed rollout")
    value = row.get("score")
    if (
        type(row.get("success")) is not bool
        or type(value) not in (float, int)
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError("Invalid success flag or score")
    return dict(layout=layout, success=row["success"], score=value)


def summarize(rows):
    return dict(
        completed=len(rows),
        success_rate=100 * fmean(r["success"] for r in rows),
        mean_progress=100 * fmean(r["score"] for r in rows),
        episodes=rows,
    )


def evaluate(args, setup, layouts, output):
    """Resume finished episodes without mixing streams or replaying ambiguous requests."""
    config = seal(
        dict(
            task=args.task,
            benchmark=args.benchmark,
            method=args.method,
            shots=args.shots,
            seed=args.seed,
            layouts=list(layouts),
            model=args.model,
            effort=args.effort,
            harness=setup.config,
            expert=read(setup.expert / "train_reference_bundle.json")["sha256"] if setup.expert else None,
        )
    )
    manifest = output / "protocol.json"
    if manifest.exists() and checked(manifest) != config:
        raise ValueError("Use another output directory for a different protocol")
    if not manifest.exists() and any(p.name != ".lock" for p in output.iterdir()):
        raise ValueError("Output directory must be empty for a new evaluation")
    write(manifest, config)
    rows, reference = [], None
    for index, layout in enumerate(layouts):
        run = output / f"episode_{index:06d}"
        saved = run / "score.json"
        if saved.is_file():
            row = checked(saved)["row"]
            if row["layout"] != layout:
                raise ValueError("Saved score belongs to another layout")
        else:
            if run.exists():
                raise RuntimeError(f"Unfinished {run.name}. Inspect the logs before retrying")
            raw = rollout(args, setup, layout, run, reference)
            row = score(raw, layout)
            write(saved, seal(dict(row=row)))
        rows.append(row)
        summary = summarize(rows)
        write(output / "summary.json", summary)
        print(f"Layout {layout}  success={row['success']}  progress={row['score'] * 100:.2f}", flush=True)
        if args.method == "self-shot" and index + 1 < len(layouts):
            # Only images, states, actions and the task definition reach the reviewer.
            document = setup.doc
            if not document:
                document = run / "task.txt"
                document.write_text("Follow the language instruction in this episode.")
            review = cli.review(
                argparse.Namespace(
                    episode_log=recording(run),
                    task_doc=document,
                    task=args.task,
                    index=index,
                    layout=layout,
                    state_dir=output / "state",
                    horizon=setup.config["predict_horizon"],
                )
            )
            reference = review["next_reference"]
            if reference and load(reference)[1]["sha256"] != review["plan_sha256"]:
                raise ValueError("Reference digest does not match the last review")
    return summary


def main(argv=None):
    args = parse(argv)
    os.umask(0o077)
    try:
        root = benchmarks.connect()
        layouts = range(args.start_layout, args.start_layout + args.episodes)
        setup = benchmarks.setup(args, layouts, root)
        if args.check:
            from roboicl.paths import configure_imports

            from .policy import Policy  # noqa: F401

            configure_imports("policy")
            from client_server.ws.model_server import PolicyServer  # noqa: F401

            print(
                json.dumps(
                    dict(
                        checked=True,
                        benchmark=setup.benchmark,
                        task=args.task,
                        method=args.method,
                        shots=args.shots,
                        layouts=len(layouts),
                        horizon=setup.config["predict_horizon"],
                    )
                )
            )
            return
        output = args.output.expanduser().resolve()
        if args.smoke:
            print(json.dumps(rollout(args, setup, layouts[0], output, None)))
            return
        endpoint()
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("Provide OPENAI_API_KEY via the process environment")
        os.environ.update(SELFSHOT_MODEL=args.model, SELFSHOT_EFFORT=args.effort)
        with cli.stream_lock(output):
            result = evaluate(args, setup, layouts, output)
        print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))
    except (ImportError, OSError, KeyError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"self-shot-eval: {exc}") from None


if __name__ == "__main__":
    main()
