# RoboTwin 2.0 evaluation adapter

Use the same policy environment and pinned RoboICL checkout as in the [evaluation guide](evaluation.md#setup). The simulator runs in its own Python environment. Prepare [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/c3ddfa8b97d5519efa828b075999bd0006778e5e) with the ALOHA embodiment, objects, background textures, motion planners and language resources. Use a compatible CUDA and PyTorch build for cuRobo and install the XPolicyLab WebSocket client dependencies in the simulator environment. The example assumes sibling directories.

```bash
export ROBOICL_ROOT="$PWD/../RoboICL"
export ROBOTWIN_ROOT="$PWD/../RoboTwin"
export ROBOTWIN_PYTHON="$PWD/../robotwin-env/bin/python"
self-shot-eval --benchmark robotwin --task pick_dual_bottles --check
self-shot-eval --benchmark robotwin --task pick_dual_bottles --smoke --output runs/motion-check
```

The smoke test selects an expert-solvable scene and runs scripted motions, with no API requests. It saves a three-camera sample, calibration and tracking residuals. It does not measure policy success.

After configuring [model access](evaluation.md#model-access), use separate directories for the two online runs.

```bash
self-shot-eval --benchmark robotwin --task pick_dual_bottles --episodes 20 \
  --method self-shot --output runs/bottles/self-shot
self-shot-eval --benchmark robotwin --task pick_dual_bottles --episodes 20 \
  --method roboicl --shots 0 --output runs/bottles/roboicl
```

- Use a native task module name. Layout index `k` starts the scene search at `100000 * (k + 1)`. The expert checks scene feasibility. Its actions stay outside the policy context.
- The adapter uses the randomized configuration with a 75° head camera, 640 × 480 RGB views, a fixed 10-row horizon and a 0.8 rad joint continuity threshold. The camera profile is created in the run directory.
- The simulator uses closed-loop inverse kinematics and its native success criterion. The two supported methods start with no expert demonstration. Each raw score is 0 or 1.
