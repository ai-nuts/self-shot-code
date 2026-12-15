"""One simulator process and, for online evaluation, one local policy server."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from .benchmarks import SOURCE
from .method import live_anchors
from .review import endpoint
from .storage import write


def environment(interpreter, paths):
    # Do not pass a login shell's provider settings, tokens or Python search paths to subprocesses.
    allowed = (
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "USER",
        "TMPDIR",
        "DISPLAY",
        "XAUTHORITY",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        "VK_DRIVER_FILES",
        "VK_ICD_FILENAMES",
        "XDG_RUNTIME_DIR",
        "XDG_CACHE_HOME",
        "TORCH_EXTENSIONS_DIR",
        "OMNI_KIT_ACCEPT_EULA",
        "ISAACSIM_ACCEPT_EULA",
        "ACCEPT_EULA",
        "OMNI_KIT_ALLOW_ROOT",
    )
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    env.update(
        PATH=os.pathsep.join([str(Path(interpreter).parent), os.environ["PATH"]]),
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
    )
    return env


def launch_policy(args, setup, run, port, reference, log):
    from roboicl.paths import python_paths

    env = environment(sys.executable, [SOURCE, *python_paths("policy")])
    env.update(
        OPENAI_API_KEY=os.environ["OPENAI_API_KEY"],
        ASTRA_ENDPOINT=endpoint(),
        ASTRA_API_MODE="responses",
        ASTRA_STREAM="1",
        ASTRA_NETWORK_MODE="direct",
        ASTRA_RETRIEVABLE_HISTORY="0",
        ASTRA_VALIDATE_RGB="1",
        ASTRA_TRACKING_GUARD="1",
        ASTRA_HARNESS_CONFIG=str(run / "harness.json"),
        ASTRA_LOG_DIR=str(run / "policy"),
        ASTRA_REASONING_EFFORT=args.effort,
    )
    if setup.data:
        env["ROBOICL_DATA_ROOT"] = str(setup.data)
    if setup.expert:
        env["ASTRA_DEMO_MANIFEST"] = str(setup.expert / "train_reference_bundle.json")
    spec = dict(
        benchmark=setup.benchmark,
        task=args.task,
        seed=args.seed,
        port=port,
        model=args.model,
        effort=args.effort,
        reference=str(reference) if reference else None,
    )
    return subprocess.Popen(
        [sys.executable, "-m", "selfshot.policy", json.dumps(spec)],
        env=env,
        cwd=run,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def wait_for_server(server, port):
    from roboicl.run import policy_socket_ready

    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("Policy server failed to start. Inspect policy.log")
        try:
            policy_socket_ready(port)
        except OSError:
            time.sleep(0.25)
        else:
            return
    raise TimeoutError("Policy server did not become ready")


def rollout(args, setup, layout, run, reference):
    from roboicl.run import stop

    run.mkdir(parents=True, exist_ok=False)
    config = dict(setup.config, live_anchor_count=live_anchors(reference or setup.expert))
    write(run / "harness.json", config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    command, paths = setup.client(args, layout, run, port)
    env = environment(setup.interpreter, paths)
    env.update(
        ROBODOJO_RUN_ID="episode",
        ASTRA_HARNESS_CONFIG=str(run / "harness.json"),
        ASTRA_TRACKING_GUARD="1",
        ASTRA_VALIDATE_RGB="1",
    )
    if setup.data:
        env.update(ROBOICL_DATA_ROOT=str(setup.data), ROBOICL_RESULTS_ROOT=str(run))
        if os.environ.get("ROBOICL_SIM_LD_PRELOAD"):
            env["LD_PRELOAD"] = os.environ["ROBOICL_SIM_LD_PRELOAD"]
    if args.smoke:
        env["ASTRA_CAMERA_PREFLIGHT"] = str(run / "capture")
    server = client = None
    with (run / "policy.log").open("w") as log, (run / "simulator.log").open("w") as sim:
        try:
            if not args.smoke:
                server = launch_policy(args, setup, run, port, reference, log)
                wait_for_server(server, port)
            client = subprocess.Popen(
                command, env=env, cwd=setup.root, stdout=sim, stderr=subprocess.STDOUT, start_new_session=True
            )
            deadline = time.monotonic() + args.timeout
            while client.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Simulator timeout in {run.name}")
                if server is not None and server.poll() is not None:
                    raise RuntimeError(f"Policy exited early. Inspect {run.name}/policy.log")
                time.sleep(0.5)
            if client.returncode:
                raise RuntimeError(f"Simulation failed. Inspect {run.name}/simulator.log")
        finally:
            stop(client)
            stop(server)
    return setup.probe(run) if args.smoke else setup.result(run)


def recording(run):
    matches = [p.parent for p in (run / "policy").glob("*/observations.jsonl") if p.stat().st_size]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one nonempty recording for {run.name}")
    return matches[0]
