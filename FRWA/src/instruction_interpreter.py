"""LLM streaming planner: restate the user instruction against the fixed workflow."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from typing import Any

from src.config import merge_parameters
from src.model_clients import OllamaClient, StructuredModelError
from src.models import MissionPlan, TaskIntent
from src.operator_data import initialize_operator_inputs
from src.prompts import PLANNER_SCHEMA, planning_system_prompt, planning_user_prompt
from src.workflow_catalog import DEFAULT_PROFILE, get_profile_steps

DeltaCallback = Callable[[dict[str, str]], None]
PartialStepsCallback = Callable[[list[dict[str, Any]]], None]

_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|$)", re.S | re.I)
_ALLOWED_OVERRIDES = set(PLANNER_SCHEMA["properties"]["parameter_overrides"]["properties"])


class PlanningError(ValueError):
    """A user-facing planning failure with structured details."""

    def __init__(self, message: str, *, code: str = "planning_error", issues: list[str] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.issues = issues or []


class InstructionInterpreter:
    """Stream an LLM plan restatement, then attach the fixed operator-manual workflow."""

    def __init__(self, text_model: OllamaClient | None, settings: dict[str, Any]) -> None:
        self.text_model = text_model
        self.settings = settings

    def interpret(
        self,
        instruction: str,
        available_params: dict[str, Any] | None = None,
        *,
        on_delta: DeltaCallback | None = None,
    ) -> TaskIntent:
        instruction = instruction.strip()
        if not instruction:
            return TaskIntent(
                "",
                0.0,
                "",
                clarification="Describe the fruit-tree reconstruction mission you want the agent to complete.",
            )
        if self.text_model is None or not getattr(self.text_model, "configured", False):
            raise PlanningError(
                "The planning model is not configured, so a mission plan cannot be generated.",
                code="model_unavailable",
                issues=["Configure models.text_llm and start Ollama before Start."],
            )

        accumulator = _StreamAccumulator(on_delta=on_delta)
        system = planning_system_prompt()
        user = planning_user_prompt(instruction, available_params or {})
        try:
            if hasattr(self.text_model, "chat_stream"):
                raw = self.text_model.chat_stream(
                    system,
                    user,
                    schema=PLANNER_SCHEMA,
                    on_delta=accumulator.feed,
                )
            else:
                raw = self.text_model.chat_json(system, user, schema=PLANNER_SCHEMA)
                accumulator.finish_from_object(raw)
        except (StructuredModelError, TypeError, ValueError) as exc:
            raise PlanningError(
                str(exc),
                code="model_contract_error",
                issues=[
                    "The local planning model did not return a valid streamed plan.",
                    "No keyword or catalog template was used.",
                ],
            ) from exc
        accumulator.finish_from_object(raw)
        return self._validate_model_intent(raw)

    def build_plan(
        self,
        instruction: str,
        user_params: dict[str, Any],
        *,
        on_delta: DeltaCallback | None = None,
        on_partial_steps: PartialStepsCallback | None = None,
    ) -> MissionPlan:
        intent = self.interpret(
            instruction,
            user_params,
            on_delta=on_delta,
        )
        if not intent.profile:
            raise PlanningError(
                intent.clarification or "The mission boundary is ambiguous.",
                code="clarification_required",
                issues=list(intent.missing_information),
            )

        steps = get_profile_steps(intent.profile)
        if on_partial_steps:
            on_partial_steps(
                [
                    {
                        "key": step.key,
                        "title": step.title,
                        "description": step.description,
                        "action": step.action,
                    }
                    for step in steps
                ]
            )
        params = initialize_operator_inputs(
            merge_parameters(self.settings, user_params, intent.parameter_overrides)
        )
        issues = self._validate_parameters(intent.profile, steps, params)
        deferred = {
            "nerfstudio_input_path",
            "global_map_path",
            "ply_path",
            "segmented_ply_path",
            "nerfstudio_export_config_path",
            "nerfstudio_output_dir",
        }
        issues = [item for item in issues if not any(name in item for name in deferred)]
        soft_notes, hard_missing = self._partition_missing_information(
            intent.missing_information, params, steps
        )
        hard_missing = tuple(
            item for item in hard_missing if not any(name in item for name in deferred)
        )
        if hard_missing:
            issues.extend(item for item in hard_missing if item not in issues)
        if issues:
            raise PlanningError(
                "The mission is understood, but required inputs are not ready.",
                code="mission_not_ready",
                issues=issues,
            )

        summary = intent.summary or intent.decision_summary or "FRWA plan generated by the Planner."
        return MissionPlan(
            mission_id=uuid.uuid4().hex[:12],
            profile=intent.profile,
            instruction=instruction,
            summary=summary,
            parameters=params,
            steps=steps,
            planning_context={
                "source": "llm_plan_workflow_steps",
                "confidence": intent.confidence,
                "decision_summary": intent.decision_summary,
                "plan_markdown": intent.plan_markdown,
                "assumptions": list(intent.assumptions) + list(soft_notes),
                "missing_information": list(hard_missing),
                "model_reported_missing_information": list(intent.missing_information),
                "selected_step_ids": [step.key for step in steps],
                "parameter_overrides": intent.parameter_overrides,
                "ignored_model_fields": list(intent.ignored_model_fields),
            },
        )

    @staticmethod
    def _validate_model_intent(raw: dict[str, Any]) -> TaskIntent:
        profile = str(raw.get("profile", "")).strip()
        if profile not in {"", DEFAULT_PROFILE}:
            raise PlanningError(f"Unsupported mission profile returned by the model: {profile}")

        proposed_overrides = raw.get("parameter_overrides") or {}
        if not isinstance(proposed_overrides, dict):
            raise PlanningError("parameter_overrides must be a JSON object.")

        overrides = {
            name: value
            for name, value in proposed_overrides.items()
            if name in _ALLOWED_OVERRIDES
            and value is not None
            and not (isinstance(value, str) and not value.strip())
        }
        known_top_level = set(PLANNER_SCHEMA["properties"])
        ignored = tuple(
            sorted(
                [f"parameter_overrides.{name}" for name in set(proposed_overrides) - _ALLOWED_OVERRIDES]
                + [name for name in set(raw) - known_top_level]
            )
        )
        raw_steps = raw.get("steps") or []
        generated = [item for item in raw_steps if isinstance(item, dict)] if isinstance(raw_steps, list) else []
        selected = tuple(str(item.get("key") or "").strip() for item in generated if str(item.get("key") or "").strip())
        clarification = str(raw.get("clarification", "")).strip()
        missing = tuple(str(item).strip() for item in (raw.get("missing_information") or []) if str(item).strip())
        assumptions = tuple(str(item).strip() for item in (raw.get("assumptions") or []) if str(item).strip())
        if not profile and not clarification:
            clarification = "Is this a fruit-tree 3D reconstruction mission using the fixed four-stage process?"

        return TaskIntent(
            profile=profile,
            confidence=max(0.0, min(1.0, float(raw.get("confidence", 0.0)))),
            summary=str(raw.get("objective", "")).strip(),
            parameter_overrides=overrides,
            clarification=clarification,
            selected_step_ids=selected,
            assumptions=assumptions,
            missing_information=missing,
            decision_summary=str(raw.get("decision_summary", "")).strip(),
            ignored_model_fields=ignored,
            plan_markdown=str(raw.get("plan_markdown") or "").strip(),
            generated_steps=tuple(generated),
        )

    @staticmethod
    def _partition_missing_information(
        missing: tuple[str, ...],
        params: dict[str, Any],
        steps: tuple[Any, ...],
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Split model notes into soft assumptions vs hard parameter blockers.

        Planning must not fail on free-form LLM remarks such as coverage quality
        confirmations. Only concrete required-parameter gaps can block a plan.
        """
        required = {name for step in steps for name in step.required_params}
        soft: list[str] = []
        hard: list[str] = []
        for item in missing:
            text = str(item).strip()
            if not text:
                continue
            name = text
            if text.startswith("Missing required parameter: "):
                name = text.split(":", 1)[1].strip()
            if name in required:
                if params.get(name) in (None, ""):
                    hard.append(f"Missing required parameter: {name}")
                continue
            if name in params and params.get(name) not in (None, ""):
                continue
            soft.append(text)
        return tuple(dict.fromkeys(soft)), tuple(dict.fromkeys(hard))

    @staticmethod
    def _validate_parameters(profile: str, steps: tuple[Any, ...], params: dict[str, Any]) -> list[str]:
        del profile
        issues: list[str] = []
        required = sorted({name for step in steps for name in step.required_params})
        for name in required:
            if params.get(name) in (None, ""):
                issues.append(f"Missing required parameter: {name}")

        if str(params.get("nerfstudio_process_kind", "images")).strip().lower() not in {"images", "video", "auto"}:
            issues.append("nerfstudio_process_kind must be 'images', 'video', or 'auto'.")
        for name in ("min_pose_count", "pointcloud_num_points"):
            if name in params:
                try:
                    if int(params[name]) <= 0:
                        raise ValueError
                except (TypeError, ValueError):
                    issues.append(f"{name} must be a positive integer.")
        return issues


class _StreamAccumulator:
    def __init__(self, *, on_delta: DeltaCallback | None = None) -> None:
        self.on_delta = on_delta
        self.content = ""
        self.thinking = ""

    def feed(self, event: dict[str, Any]) -> None:
        thinking = str(event.get("thinking") or "")
        content = str(event.get("content") or "")
        if thinking:
            self.thinking += thinking
            if self.on_delta:
                self.on_delta({"kind": "thinking", "text": self.thinking})
        if content:
            self.content += content
            if self.on_delta:
                self.on_delta({"kind": "plan", "text": visible_plan_text(self.content)})

    def finish_from_object(self, raw: dict[str, Any]) -> None:
        markdown = str(raw.get("plan_markdown") or "").strip()
        if markdown and self.on_delta:
            self.on_delta({"kind": "plan", "text": markdown})


def visible_plan_text(buffer: str) -> str:
    cleaned = _THINK_BLOCK.sub("", buffer).strip()
    # Only stream plan_markdown. Showing objective/summary first and then replacing
    # them with plan_markdown looks like the Planner is overwriting itself.
    markdown = extract_json_string_field(cleaned, "plan_markdown").strip()
    if markdown:
        return markdown
    # Raw JSON tokens must never reach the chat body: they have no spaces and stretch
    # the window into a wide, one-line white strip.
    return "Writing the mission plan…"


def extract_json_string_field(buffer: str, field: str) -> str:
    match = re.search(rf'"{re.escape(field)}"\s*:\s*"', buffer)
    if not match:
        return ""
    chars: list[str] = []
    escaped = False
    for char in buffer[match.end() :]:
        if escaped:
            mapping = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}
            chars.append(mapping.get(char, char))
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            break
        chars.append(char)
    return "".join(chars)


def extract_partial_steps(buffer: str) -> list[dict[str, Any]]:
    cleaned = _THINK_BLOCK.sub("", buffer)
    match = re.search(r'"steps"\s*:\s*\[', cleaned)
    if not match:
        return []
    rest = cleaned[match.end() :]
    decoder = json.JSONDecoder()
    steps: list[dict[str, Any]] = []
    index = 0
    while index < len(rest):
        while index < len(rest) and rest[index] in " \n\r\t,":
            index += 1
        if index >= len(rest) or rest[index] in "]":
            break
        if rest[index] != "{":
            break
        try:
            obj, end = decoder.raw_decode(rest, index)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            steps.append(obj)
        index = end
    return steps
