"""Exercise stream ordering, resumption, protocol isolation and coordinate conversion."""

import io
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from selfshot import evaluate, grasp_center, recording, review, rollout
from selfshot.storage import checked, read, seal, write


def result(layout, score=0.5):
    return {"details": {str(layout): {"layout_id": layout, "success": score == 1, "score": score}}}


class Evaluation(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name)
        self.args = evaluate.parse(["--task", "cover_blocks", "--episodes", "2", "--output", folder.name])
        self.scope = SimpleNamespace(config={"predict_horizon": 15}, expert=None, doc=Path("task.json"))
        self.rollouts = []

    def run_layout(self, args, scope, layout, run, reference):
        self.rollouts.append((layout, reference))
        (run / "policy" / "episode").mkdir(parents=True)
        (run / "policy" / "episode" / "observations.jsonl").write_text("{}\n")
        return result(layout, 1 if layout else 0.5)

    def stream(self):
        with patch.object(evaluate, "rollout", self.run_layout), redirect_stdout(io.StringIO()):
            return evaluate.evaluate(self.args, self.scope, range(2), self.output)

    def test_only_the_next_layout_receives_a_reviewed_reference(self):
        response = {"next_reference": "reference", "plan_sha256": "digest"}
        with (
            patch.object(evaluate.cli, "review", return_value=response) as reviewer,
            patch.object(evaluate, "load", return_value=({}, {"sha256": "digest"})),
        ):
            summary = self.stream()
            reviewer.assert_called_once()
            args = reviewer.call_args.args[0]
            self.assertEqual((args.layout, args.index, args.horizon), (0, 0, 15))
            self.assertFalse({"success", "score", "result"} & vars(args).keys())
            self.assertEqual(self.rollouts, [(0, None), (1, "reference")])
            self.assertEqual((summary["success_rate"], summary["mean_progress"]), (50, 75))

    def test_baseline_never_learns_or_replays_saved_scores(self):
        self.args.method = "roboicl"
        with patch.object(evaluate.cli, "review", side_effect=AssertionError):
            first = self.stream()
            self.assertEqual(first, self.stream())
            self.assertEqual(first, read(self.output / "summary.json"))
            self.assertEqual(self.rollouts, [(0, None), (1, None)])
        self.args.seed = 1
        with self.assertRaisesRegex(ValueError, "different protocol"):
            self.stream()

    def test_unknown_rollout_status_is_not_retried(self):
        self.args.method = "roboicl"
        self.stream()
        (self.output / "episode_000001" / "score.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "Unfinished"):
            self.stream()
        self.assertEqual(len(self.rollouts), 2)

    def test_reference_must_match_the_review(self):
        with (
            patch.object(
                evaluate.cli, "review", return_value={"next_reference": "r", "plan_sha256": "original"}
            ),
            patch.object(evaluate, "load", return_value=({}, {"sha256": "modified"})),
        ):
            with self.assertRaisesRegex(ValueError, "digest"):
                self.stream()
        self.assertEqual(len(self.rollouts), 1)

    def test_only_a_single_complete_native_result_is_scored(self):
        for bad in (
            result(9),
            result(0, 2),
            result(0, float("nan")),
            result(0, False),
            dict(result(0), policy_error=True),
            {"details": {}},
        ):
            with self.subTest(report=bad), self.assertRaises(ValueError):
                evaluate.score(bad, 0)
        bad = result(0)
        bad["details"]["0"]["score_kind"] = "interrupted_current_state"
        with self.assertRaises(ValueError):
            evaluate.score(bad, 0)

    def test_incompatible_arguments_fail_before_any_external_imports(self):
        for options in (
            ["--shots", "1"],
            ["--seed", "-1"],
            ["--reference", "bundle"],
            ["--benchmark", "robotwin", "--method", "roboicl", "--shots", "1"],
            ["--benchmark", "robotwin", "--seed", "1"],
            ["--task", "../wrong"],
        ):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                evaluate.parse(["--check", "--task", "cover_blocks", *options])

    def test_recording_selection_ignores_an_empty_reset(self):
        for name in ("empty", "live"):
            folder = self.output / "policy" / name
            folder.mkdir(parents=True)
            (folder / "observations.jsonl").write_text("" if name == "empty" else "{}")
        self.assertEqual(rollout.recording(self.output).name, "live")
        (self.output / "policy/empty/observations.jsonl").write_text("{}")
        with self.assertRaises(RuntimeError):
            rollout.recording(self.output)

    def test_state_digest_detects_an_edit(self):
        file = self.output / "artifact.json"
        write(file, seal({"layout": 0}))
        write(file, dict(read(file), layout=1))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            checked(file)

    def test_missing_recording_frames_fail_cleanly(self):
        (self.output / "observations.jsonl").touch()
        with self.assertRaisesRegex(ValueError, "no observations"):
            recording.read_episode(self.output)


class Boundaries(TestCase):
    def test_both_wrists_round_trip_under_rotation(self):
        wrist = {"left_ee_pose": [0, 0, 0, 1, 0, 0, 0], "right_ee_pose": [0.1, 0, 0, 0, 0, 0, 1]}
        center = grasp_center.to_center(wrist)
        self.assertAlmostEqual(center["left_ee_pose"][0], 0.145)
        self.assertAlmostEqual(center["right_ee_pose"][0], -0.045)
        self.assertEqual(grasp_center.to_link(center), wrist)
        rows = [[0, 0, 0, 0, 0, 0.12, 1, 0.01, 0, 0, 0, 0, -0.14, 0.5]] * 3
        shifted = grasp_center.convert_rows(rows, center, -1)
        self.assertNotEqual(shifted[0][:3], rows[0][:3])
        np.testing.assert_allclose(grasp_center.convert_rows(shifted, wrist, 1), rows, atol=1e-6)

    def test_simulator_does_not_inherit_provider_or_shell_settings(self):
        with patch.dict(
            os.environ,
            dict.fromkeys(
                ["OPENAI_API_KEY", "ASTRA_API_KEY", "ASTRA_ENDPOINT", "GH_TOKEN", "SELFSHOT_RESPONSES_URL"],
                "",
            ),
        ):
            env = rollout.environment("python", [Path("src")])
        self.assertFalse(any(k.startswith(("OPENAI_", "ASTRA_", "GH_", "SELFSHOT_")) for k in env))
        self.assertEqual(env["PYTHONPATH"], "src")

    def test_reviewer_refuses_insecure_endpoints(self):
        for value in (
            "http://example.org/responses",
            "https://example.org/responses?x=1",
            "https://example.org/responses#section",
            "https://example.org/other",
        ):
            with patch.dict(os.environ, SELFSHOT_RESPONSES_URL=value), self.assertRaises(ValueError):
                review.endpoint()

    def test_review_logs_omit_image_bytes_and_untrusted_response_text(self):
        with TemporaryDirectory() as directory:
            log = Path(directory) / "check.log"
            review._archive(
                log,
                {"image_url": "camera data"},
                {"status": "completed", "content": "unrelated text"},
                {},
                1,
                None,
            )
            self.assertNotIn("camera data", log.read_text())
            self.assertNotIn("unrelated text", log.read_text())
            self.assertEqual(read(log)["response"]["status"], "completed")
