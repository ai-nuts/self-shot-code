"""Review one recorded episode in a sequential Self-Shot stream."""

import argparse
import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path

from .history import current_reference
from .method import learn
from .storage import checked, seal, write


@contextmanager
def stream_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("A Self-Shot review is already running for this stream.") from exc
        yield


def review(args):
    log = args.episode_log.resolve()
    for name in ("observations.jsonl", "decisions.jsonl", "tool_results.jsonl"):
        if not (log / name).is_file():
            raise ValueError(f"Missing recording file: {log / name}")
    documentation = args.task_doc.read_text(encoding="utf-8").strip()
    if args.task_doc.suffix.lower() == ".json":
        documentation = json.loads(documentation)["official_task_documentation"]
    if not isinstance(documentation, (str, dict)) or not documentation:
        raise ValueError("Task documentation must contain non-empty text or an object.")
    if not 0 <= args.index < 999999 or args.layout < 0 or args.horizon < 1:
        raise ValueError("Require 0 <= index < 999999, layout >= 0, and horizon >= 1.")

    root = args.state_dir.resolve()
    case = root / f"episode_{args.index:06d}"
    config = seal({"task": args.task, "horizon": args.horizon})
    input_record = seal(
        {"layout": args.layout, "log": os.path.relpath(log, root), "documentation": documentation}
    )
    with stream_lock(root):
        config_path = root / "stream.json"
        input_path = case / "input.json"
        if config_path.exists() and checked(config_path) != config:
            raise ValueError("Use a separate state directory for a different task or horizon.")
        if args.index > 0:
            previous = root / f"episode_{args.index - 1:06d}"
            if not (previous / "learning" / "experience.json").is_file():
                raise ValueError("Review earlier episodes in order, starting with index 0.")
            checked(previous / "learning" / "experience.json")
        if input_path.exists() and checked(input_path) != input_record:
            raise ValueError("This episode index is already bound to a different recording or task document.")
        write(config_path, config)
        write(input_path, input_record)
        learn(
            case,
            log,
            layout=args.layout,
            episode_index=args.index,
            task=args.task,
            horizon=args.horizon,
            documentation=documentation,
        )
        reference, sha256 = current_reference(root, f"episode_{args.index + 1:06d}")
    return {
        "experience": str(case / "learning" / "experience.json"),
        "next_reference": str(reference) if reference else None,
        "plan_sha256": sha256,
    }


def main():

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state-dir", type=Path, required=True, help="Persistent directory for one ordered task stream"
    )
    parser.add_argument(
        "--episode-log", type=Path, required=True, help="Directory containing one policy recording"
    )
    parser.add_argument("--task-doc", type=Path, required=True, help="Task text, or RoboICL task JSON")
    parser.add_argument("--task", required=True, help="Task identifier shared by all episodes in the stream")
    parser.add_argument("--index", type=int, required=True, help="Zero-based episode index within the stream")
    parser.add_argument("--layout", type=int, required=True, help="Simulator layout ID of this recording")
    parser.add_argument(
        "--horizon", type=int, required=True, help="Original policy prediction horizon in action rows"
    )
    args = parser.parse_args()
    try:
        print(json.dumps(review(args), indent=2))
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"self-shot: {exc}\n")


if __name__ == "__main__":
    main()
