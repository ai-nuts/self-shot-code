# Evaluating an ordered stream

The evaluation unit is one task, one method and a sequence of layouts. A fresh stream starts without any experience from other tasks. Use the same seed, layout order, model and reasoning effort for each method in a comparison.

## Setup

1. Install the Python package as in the [quick start](../README.md#quick-start). Keep this environment active for the policy and reviewer.
2. Prepare a separate Isaac Sim environment with [RoboICL's simulator requirements](https://github.com/Mosi-AI/RoboICL/blob/a7d652a9f8d4363aa90c0bda00004686af0589d8/README.md). The commands below assume its interpreter is available as `python` in the sibling directory `sim-env/bin`. Change that variable to match your installation. The launcher also accepts a local interpreter wrapper when the host needs renderer settings.
3. Fetch the tested RoboICL revision and its matching submodules. Run these commands from the Self-Shot checkout.

```bash
export ROBOICL_ROOT="$PWD/../RoboICL"
export ROBOICL_SIM_PYTHON="$PWD/../sim-env/bin/python"
export ROBOICL_DATA_ROOT="$PWD/../robodojo-data"

git clone https://github.com/Mosi-AI/RoboICL.git "$ROBOICL_ROOT"
git -C "$ROBOICL_ROOT" checkout --detach a7d652a9f8d4363aa90c0bda00004686af0589d8
git -C "$ROBOICL_ROOT" submodule update --init --recursive
python -m pip install -r "$ROBOICL_ROOT/setup/requirements-policy.txt"
"$ROBOICL_SIM_PYTHON" -m pip install -r "$ROBOICL_ROOT/setup/requirements-sim.txt" \
  -c "$ROBOICL_ROOT/setup/constraints-sim.txt"
```

Use an existing verified asset installation or fetch the asset tree through Git LFS. The external cache can be large. Skip this download if you already have the matching asset manifest and layouts.

```bash
python "$ROBOICL_ROOT/setup/fetch_assets.py" \
  --data-root "$ROBOICL_DATA_ROOT" --cache "$PWD/../robodojo-cache"
self-shot-eval --task cover_blocks --episodes 20 --check
self-shot-eval --task cover_blocks --smoke --output runs/camera-check
```

`--check` validates the task, interpreter, asset manifest, requested layout files, policy imports and any expert reference. `--smoke` launches one scene on the GPU and reports camera frames. Neither calls the model. Each probe needs an unused output path.

## Model access

Use a trusted local secret manager or process environment to provide `OPENAI_API_KEY`. The launcher reads the credential at runtime and excludes it from the simulator environment. Do not put credentials in shell arguments, files in this repository, URLs or recorded examples.

The policy and reviewer use the Responses API. The default model is `gpt-6.2-astra` with `medium` reasoning effort. Availability depends on your provider. Set `--model` and `--effort` explicitly for another configuration. A custom `SELFSHOT_RESPONSES_URL` must be a trusted HTTPS endpoint ending in `/responses`, without embedded credentials, query parameters or fragments. The provider receives task instructions, camera observations and robot state. Online rollouts and review calls can incur charges.

## Matched runs

```bash
self-shot-eval --task cover_blocks --seed 0 --start-layout 0 --episodes 20 \
  --method self-shot --model gpt-6.2-astra --effort medium --output runs/cover/self-shot
self-shot-eval --task cover_blocks --seed 0 --start-layout 0 --episodes 20 \
  --method roboicl --shots 0 --model gpt-6.2-astra --effort medium --output runs/cover/roboicl
```

Both methods communicate actions in the grasp-center frame. RoboICL still validates wrist commands after conversion. The empty context retains 25 live action chunks. A reference reduces that budget to 12. Self-Shot can use up to 20 images in its reference. It reviews each layout with a successor, then attaches the selected reference to the next policy request. An episode count of one tests the initial behavior only.

### Verified RoboICL 1-shot

The [upstream setting](https://github.com/Mosi-AI/RoboICL/blob/a7d652a9f8d4363aa90c0bda00004686af0589d8/configs/references/one_shot_j12_b12.json) specifies demonstrations for 22 RoboDojo tasks. The fixed baseline reuses the same verified demonstration throughout a stream.

```bash
python "$ROBOICL_ROOT/setup/fetch_reference.py" cover_blocks --data-root "$ROBOICL_DATA_ROOT"
self-shot-eval --task cover_blocks --method roboicl --shots 1 --episodes 20 --check
self-shot-eval --task cover_blocks --method roboicl --shots 1 --episodes 20 \
  --output runs/cover/roboicl-expert
```

For an independently prepared reference, pass `--reference` pointing to a directory with `train_reference_bundle.json` and `verification.json`. Use `--reference-setting` for the corresponding RoboICL manifest if the default setting does not contain that demonstration. Upstream validation checks task, source hash, action windows and prediction horizon. Keep custom results separate from the original setting.

## Reading and resuming results

| File under the output directory | Contents |
|---|---|
| `protocol.json` | Method, ordered layouts, model and controller settings |
| `summary.json` | Completed layout count, success rate in percent, mean progress on a 0–100 scale and the per-layout rows |
| `episode_000000/score.json` | Simulator success flag and a raw score between 0 and 1 |
| `state/episode_000000/learning/experience.json` | Visual judgment, revision decision and the reference for the next layout |

Repeat the original command with identical settings to reuse recorded scores and completed review steps. Each output directory is locked while active. An interrupted rollout without a score, or a review whose response status is unknown, requires inspection before retrying. Use a new output directory for a fresh run. Keep recordings and model logs private. They may contain images, generated text, provider responses and local filesystem metadata.

The table in the README reports the [project's recorded results](https://ai-nuts.github.io/self-shot/#results). This runner uses the pinned upstream RoboDojo scorer. The original experiments used a local scoring fix for `pour_by_language`. Record the scorer revision when comparing that task.

## Reviewing a recording

The review command accepts a policy recording containing `observations.jsonl`, `decisions.jsonl` and `tool_results.jsonl`. Use the grasp-center convention, original prediction horizon, task documentation and zero-based stream order. The command may call the reviewer model when cached judgments are absent.

```bash
self-shot --state-dir runs/review --episode-log "$RECORDING" \
  --task cover_blocks --task-doc "$ROBOICL_ROOT/configs/tasks/cover_blocks.json" \
  --index 0 --layout 0 --horizon 15
```

The JSON response contains the experience file and, when available, the next reference directory and its plan digest. The reviewer reads the visual and action logs directly. Keep the source recordings in place while the stream is active.
