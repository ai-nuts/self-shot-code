"""RoboICL policy with a grasp-center frame and an optional, verified self-reference."""

import asyncio
import hashlib
import json
import os
import sys

from roboicl.policy.dialogue_policy import Model as DialogueModel
from roboicl.policy.image_budget import assert_image_budget

from . import grasp_center, recording, segments

ROBOTWIN_PROMPT = (
    (
        "Control dual ARX X5 from RGB,",
        "Control a dual-arm robot (RoboTwin aloha-agilex: two 6-DOF arms, each with a parallel gripper) from RGB,",
    ),
    (
        "Commands run at 25Hz. ",
        "Each action row is one target: a motion planner moves both arms to it before the next row starts, and a target it "
        "cannot reach leaves that arm where it is. ",
    ),
)


class Policy(DialogueModel):
    def __init__(self, config, reference=None):
        self.reference = reference
        self.task = config["task_name"]
        self._frame = "live"
        super().__init__(config)
        if self.dialogue_config.action_space != "ee_delta":
            raise ValueError("Grasp-center conversion requires EE deltas")
        if config["bench_name"] == "RoboTwin":
            for source, replacement in ROBOTWIN_PROMPT:
                if source not in self.base_prompt:
                    raise ValueError("Unsupported RoboICL prompt for RoboTwin")
                self.base_prompt = self.base_prompt.replace(source, replacement)
        self.base_prompt = self.prompt = grasp_center.prompt(self.base_prompt)

    def update_obs(self, obs):
        """grasp_center: everything the simulator reports in link6 (state, the echoed command, the calibration sample) is moved
        to the grasp center before RoboICL archives it, so the archive, the receipts and the logs are all in the model's frame."""
        obs = dict(obs, state=grasp_center.to_center(obs.get("state", {})))
        meta = dict(obs.get("astra_meta", {}))
        if meta.get("executed_action") is not None:
            meta["executed_action"] = grasp_center.to_center(meta["executed_action"])
        context = meta.get("head_calibration_context")
        if context is not None and "initial_sample" in context:
            sample = dict(
                context["initial_sample"], state=grasp_center.to_center(context["initial_sample"]["state"])
            )
            meta["head_calibration_context"] = dict(context, initial_sample=sample)
        obs["astra_meta"] = meta
        super().update_obs(obs)

    def _convert_tensor(self, rows, state):
        """grasp_center: the rows move the grasp center. They are rewritten as link6 rows and validated by RoboICL unchanged, so its
        bounds and the simulator act on the wrist as before; the simulator gets the link6 commands."""
        frame = self._frame
        if frame == "native":
            return super()._convert_tensor(rows, state)
        if not grasp_center.well_formed(rows):
            return super()._convert_tensor(rows, state)  # RoboICL's own shape and type errors
        try:
            commands = super()._convert_tensor(
                grasp_center.convert_rows(rows, state, -1), grasp_center.to_link(state)
            )
        except ValueError as exc:
            raise ValueError(str(exc) + grasp_center.WRIST_NOTE) from exc
        return [grasp_center.command_to_center(c) for c in commands] if frame == "center" else commands

    def _initialize(self):
        try:
            # Upstream verifies the expert reference in the original wrist frame.
            self._frame = "native"
            super()._initialize()
            n = self.fixed_prefix_length
            fixed, _ = grasp_center.center_messages(self.messages[:n])
            self.messages[:n] = fixed
            self._frame = "center"
            if self.reference:
                self._insert_self_reference()
            payload = {
                "model": self.model_name,
                "instructions": self.prompt,
                "tools": self.frozen_tools,
                "prefix": self.messages[: self.fixed_prefix_length],
                "effort": self.effort,
            }
            self.stable_prefix_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        finally:
            self._frame = "live"

    def _insert_self_reference(self):
        """Insert historical TRAIN chunks before the live camera calibration."""
        child, plan = recording.load(self.reference)
        if plan["task"] != self.task:
            raise ValueError("A self-reference must belong to the active task")
        c, n = self.dialogue_config, self.fixed_prefix_length
        prefix = self.messages[:n]
        if (
            self.demo
            or n < 2
            or plan["horizon"] != c.predict_horizon
            or segments.observation_step(prefix[0]) is not None
            or any("prompt_cache_breakpoint" in p for p in prefix[0]["content"])
        ):
            raise ValueError("self segments need the plain 0-shot prefix with a live calibration item")
        block = []  # a composed reference has one part per own episode; the task text heads the first only
        for index, (part_child, part_plan) in enumerate(recording.parts(child, plan)):
            block += segments.messages(
                part_child,
                part_plan,
                prefix[0]["content"] if index == 0 else [],
                self._convert_tensor,
                cameras=c.demo_cameras,
                frame0_cameras=c.demo_frame0_cameras,
                image_profile=c.image_profile,
                image_detail=c.image_detail,
                image_layout=c.image_layout,
            )
        calls = [m["call_id"] for m in block if m.get("type") == "function_call"]
        if len(calls) != len(set(calls)):
            raise ValueError("two TRAIN chunks of the self reference share a call id")
        block.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "END OF FIXED TASK REFERENCE. Subsequent observations belong to the active episode.",
                    }
                ],
            }
        )
        fixed = block + prefix[1:]
        images = sum(p.get("type") == "input_image" for m in fixed for p in m.get("content", []))
        if images > plan["image_budget"]:
            raise ValueError("self segments exceed their image budget")
        self.seen_call_ids.update(m["call_id"] for m in block if m.get("type") == "function_call")
        self.live_history_tail_start += len(fixed) - n
        self.messages, self.fixed_prefix_length = fixed + self.messages[n:], len(fixed)
        if self.live_memory and c.max_context_images is not None:
            self.image_budget_plan = assert_image_budget(
                images,
                c.live_anchor_count,
                c.feedback_cameras,
                c.image_layout,
                max_images=c.max_context_images,
                retain_latest=c.live_retain_latest,
            )

        self._log(
            "self_reference.jsonl",
            {
                "sha256": plan["sha256"],
                "chunks": len(plan["starts"]),
                "images": images,
                "parts": len(recording.parts(child, plan)),
            },
        )


def serve(spec):
    from roboicl.paths import configure_imports

    configure_imports("policy")
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    # The upstream client reads a separate variable. Keep the value out of CLI
    # arguments, run manifests, and the simulator process.
    os.environ["ASTRA_API_KEY"] = os.environ.pop("OPENAI_API_KEY")
    config = dict(
        policy_name="RoboICL",
        model=spec["model"],
        bench_name=spec["benchmark"],
        task_name=spec["task"],
        seed=spec["seed"],
        action_type="ee",
        max_chunk=64,
        max_tool_rounds=16,
        reasoning_effort=spec["effort"],
    )
    policy = Policy(config, spec.get("reference"))
    server = PolicyServer(
        policy,
        PolicyServerConfig(host="127.0.0.1", port=spec["port"], ws_ping_interval_s=30, ws_ping_timeout_s=600),
    )
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    serve(json.loads(sys.argv[1]))
