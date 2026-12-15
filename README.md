<p align="center">
  <a href="https://ai-nuts.github.io/self-shot/"><img src="docs/assets/self-shot.png" width="100%" alt="Self-Shot In-Context Learning for Robot-Use Agents"/></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.20074"><img src="docs/assets/icons/paper.svg" height="38" alt="Paper"/></a>
  <a href="https://ai-nuts.github.io/self-shot/"><img src="docs/assets/icons/project.svg" height="38" alt="Project page"/></a>
  <a href="https://ai-nuts.github.io/self-shot/#video"><img src="docs/assets/icons/video.svg" height="38" alt="Video"/></a>
  <a href="#quick-start"><img src="docs/assets/icons/quick-start.svg" height="38" alt="Quick start"/></a>
  <a href="docs/evaluation.md"><img src="docs/assets/icons/evaluation.svg" height="38" alt="Evaluation guide"/></a>
  <a href="#citation"><img src="docs/assets/icons/citation.svg" height="38" alt="Citation"/></a>
</p>

# Self-Shot In-Context Learning for Robot-Use Agents

**Can a robot make its own demonstrations?** Self-Shot starts a task with no expert examples. After each attempt, the agent reviews what it saw and did, then puts selected images and action sequences into context for the next layout. The model weights stay fixed.

<p align="center">
  <a href="https://ai-nuts.github.io/self-shot/#video"><img src="docs/assets/self-shot-en.webp" width="704" alt="Watch Self-Shot turn successful grasps into a demonstration for the next layout."/></a>
</p>

## How it works

| Stage | What the agent does |
|:---|:---|
| **01 · Slice** | Finds grasps, releases and repeated presses in the recorded motions. |
| **02 · Judge** | Checks the camera views before and after each interaction against the instruction and task description. |
| **03 · Compose** | Selects a complete attempt when available, or combines useful segments from partially completed attempts. |
| **04 · Revise** | Compares the candidate with the current demonstration and retires examples that repeatedly fail to transfer. |

The reviewer sees camera images, robot state, executed actions and task text. Simulator success flags and progress scores are used only for reporting.

| First layout · 8720 | Next layout · 7310 |
|:---:|:---:|
| ![The robot sets the final digit on its pad to complete 8720.](docs/assets/first-layout.webp) | ![The robot arranges a different set of digits into 7310.](docs/assets/next-layout.webp) |

In the first layout, the robot drops the **0** short of its pad. A later grasp puts it in place. Self-Shot keeps the successful placement and reuses it when the digits change. These clips show the end of the first attempt and a sped-up view of the next one. [Inspect the original recordings](https://ai-nuts.github.io/self-shot/#idea).

## RoboDojo results

Mean progress on a 0–100 scale, with **GPT-6.2 Astra** at medium reasoning effort. Both methods start with zero expert examples and run 20 layouts per task.

| Category | Tasks | RoboICL 0-shot | Self-Shot 0-shot |
|:---|---:|---:|---:|
| Generalization | 12 | 35.48 | **53.13** |
| Memory | 6 | 44.42 | **71.79** |
| Precision | 8 | 25.81 | **34.50** |
| Long-Horizon | 8 | 40.83 | **48.72** |
| Open | 8 | 61.63 | **65.78** |
| **All tasks** | **42** | **40.91** | **53.82** |

Each task contributes equally to the overall mean. [Explore the per-task scores and success rates](https://ai-nuts.github.io/self-shot/#results).

## Quick start

Use Linux and Python 3.11. The small example runs on CPU with three synthetic, already-reviewed episodes. It needs no model access or simulator.

```bash
git clone https://github.com/ai-nuts/self-shot-code.git
cd self-shot-code
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/compose.py
python -m unittest discover -s tests
```

The first episode supplies one useful placement. The second completes the task and becomes the demonstration. The third takes longer, so the second stays in context.

## Evaluate on RoboDojo

Follow the [environment and data setup](docs/evaluation.md#setup) first. Then check all 20 layouts and inspect a single camera capture without calling a model.

```bash
self-shot-eval --task cover_blocks --episodes 20 --check
self-shot-eval --task cover_blocks --smoke --output runs/camera-check
```

For an online comparison, provide model access through the environment and run both methods on the same ordered layouts. These commands make billable model calls.

```bash
self-shot-eval --task cover_blocks --method self-shot --episodes 20 --output runs/cover/self-shot
self-shot-eval --task cover_blocks --method roboicl --episodes 20 --output runs/cover/roboicl
```

Each run writes a `summary.json` with per-layout results, success rate and mean progress. See the [evaluation guide](docs/evaluation.md) for the verified RoboICL 1-shot baseline, resuming an interrupted stream and reviewing existing recordings.

## Code map

| Entry | Purpose |
|:---|:---|
| [Self-Shot](src/selfshot/method.py) | Interaction review, step alignment, demonstration selection and revision |
| [Policy adapter](src/selfshot/policy.py) | Grasp-center actions and a verified in-context reference |
| [Evaluator](src/selfshot/evaluate.py) | Ordered layouts, isolated simulator runs and aggregate metrics |
| [Recording reviewer](src/selfshot/cli.py) | Turn a completed policy recording into a reference for the next attempt |

## Citation


```bibtex
@misc{zhao2026selfshotincontextlearningrobotuse,
  title={Self-Shot In-Context Learning for Robot-Use Agents},
  author={Qihao Zhao and Zeyang Guan and Yangyu Huang and Yalun Dai and Lingao Xiao and Rui Gong and Haozhe Du and Xuehui Yu and Hao Li and Yunqi Cao and Luming Zhan and Ye Lu and Haowen Bai and Scarlett Li and Kim-Hui Yap},
  year={2026},
  eprint={2612.20074},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.20074},
}
```

## License

The Self-Shot code is available under the [MIT License](LICENSE).

Built on [RoboICL](https://github.com/Mosi-AI/RoboICL) and [RoboDojo](https://github.com/Mosi-AI/RoboDojo). See [attribution and licenses](NOTICE.md).
