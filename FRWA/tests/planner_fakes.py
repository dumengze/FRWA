"""Deterministic LLM stand-ins for planner unit tests."""

from __future__ import annotations

from typing import Any

from src.workflow_catalog import DEFAULT_PROFILE, get_profile_steps


def generated_plan_payload(instruction: str) -> dict[str, Any]:
    snippet = instruction.strip().split(".")[0][:72]
    steps = []
    for step in get_profile_steps(DEFAULT_PROFILE):
        steps.append(
            {
                "key": step.key,
                "title": f"LLM: {step.title} — {snippet}",
                "description": f"Written for this request: {snippet}. {step.description}",
                "action": step.action,
                "target_key": step.target_key,
            }
        )
    return {
        "profile": DEFAULT_PROFILE,
        "confidence": 0.91,
        "objective": f"Carry out fruit-tree reconstruction for: {snippet}",
        "decision_summary": f"Streamed a reconstruction plan for `{snippet}`.",
        "plan_markdown": (
            f"# Plan for this request\n\n"
            f"The operator asked: {instruction.strip()}\n\n"
            "Follow the fruit-tree reconstruction process. Mapping and UAV capture are operator handoffs.\n"
        ),
        "steps": steps,
        "parameter_overrides": {},
        "assumptions": ["Operator data paths will be collected when a step needs them."],
        "missing_information": [],
        "clarification": "",
    }


def _instruction_from_user(user: str) -> str:
    text = user.strip()
    if "USER INSTRUCTION" in text:
        text = text.split("USER INSTRUCTION", 1)[1]
        text = text.split("CURRENTLY AVAILABLE", 1)[0]
    return text.strip()


class StreamingPlanner:
    configured = True

    def __init__(self, instruction: str = "Reconstruct one fruit tree") -> None:
        self.payload = generated_plan_payload(instruction)
        self.stream_calls = 0

    def chat_json(self, system, user, *, schema=None):
        del system, schema
        self.payload = generated_plan_payload(_instruction_from_user(user))
        return self.payload

    def chat_stream(self, system, user, *, schema=None, on_delta=None):
        import json

        del system, schema
        self.stream_calls += 1
        self.payload = generated_plan_payload(_instruction_from_user(user))
        encoded = json.dumps(self.payload, ensure_ascii=False)
        chunk_size = max(24, len(encoded) // 8)
        for index in range(0, len(encoded), chunk_size):
            if callable(on_delta):
                on_delta({"thinking": "", "content": encoded[index : index + chunk_size]})
        return self.payload


class EightStepPlanner(StreamingPlanner):
    """A model that still emits a truncated `steps` array; the runtime must ignore it."""

    def chat_json(self, system, user, *, schema=None):
        payload = super().chat_json(system, user, schema=schema)
        payload["steps"] = list(payload.get("steps") or [])[:8]
        return payload

    def chat_stream(self, system, user, *, schema=None, on_delta=None):
        import json

        del system, schema
        self.stream_calls += 1
        self.payload = generated_plan_payload(_instruction_from_user(user))
        self.payload["steps"] = list(self.payload.get("steps") or [])[:8]
        encoded = json.dumps(self.payload, ensure_ascii=False)
        if callable(on_delta):
            on_delta({"thinking": "", "content": encoded})
        return self.payload


class UnrelatedPlanner:
    configured = True

    def chat_json(self, system, user, *, schema=None):
        del system, user, schema
        return {
            "profile": "",
            "confidence": 0.2,
            "objective": "",
            "decision_summary": "",
            "plan_markdown": "",
            "steps": [],
            "parameter_overrides": {},
            "assumptions": [],
            "missing_information": [],
            "clarification": "Is this a fruit-tree 3D reconstruction mission?",
        }

    def chat_stream(self, system, user, *, schema=None, on_delta=None):
        payload = self.chat_json(system, user, schema=schema)
        if callable(on_delta):
            on_delta({"thinking": "", "content": str(payload)})
        return payload


class BrokenPlanner:
    configured = True

    def chat_json(self, system, user, *, schema=None):
        from src.model_clients.ollama import StructuredModelError

        raise StructuredModelError("The model returned invalid JSON: Expecting ',' delimiter")

    def chat_stream(self, system, user, *, schema=None, on_delta=None):
        return self.chat_json(system, user, schema=schema)
