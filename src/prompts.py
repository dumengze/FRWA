"""High-quality English prompt contracts for the Planner agent."""

from __future__ import annotations

import json
from typing import Any

from src.operator_manual import OPERATION_MANUAL_REFERENCE
from src.workflow_catalog import DEFAULT_PROFILE, allowed_action_catalog


PLANNER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "profile": {
            "type": "string",
            "enum": ["", DEFAULT_PROFILE],
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "objective": {"type": "string"},
        "decision_summary": {"type": "string"},
        "plan_markdown": {"type": "string"},
        "parameter_overrides": {
            "type": "object",
            "properties": {
                "nerfstudio_input_path": {"type": "string"},
                "nerfstudio_output_dir": {"type": "string"},
                "nerfstudio_training_output_dir": {"type": "string"},
                "nerfstudio_export_dir": {"type": "string"},
                "global_map_path": {"type": "string"},
                "segmented_ply_path": {"type": "string"},
                "min_pose_count": {"type": "integer"},
                "pointcloud_num_points": {"type": "integer"},
                "nerfstudio_process_kind": {"type": "string", "enum": ["images", "video", "auto"]},
                "nerfstudio_export_config_path": {"type": "string"},
            },
            "additionalProperties": True,
        },
        "assumptions": {"type": "array", "items": {"type": "string"}},
        "missing_information": {"type": "array", "items": {"type": "string"}},
        "clarification": {"type": "string"},
    },
    "required": [
        "profile",
        "confidence",
        "objective",
        "decision_summary",
        "plan_markdown",
        "parameter_overrides",
        "assumptions",
        "missing_information",
        "clarification",
    ],
    "additionalProperties": True,
}


STEP_AUDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "explanation": {"type": "string"},
        "missing_evidence": {"type": "array", "items": {"type": "string"}},
        "suggested_fixes": {"type": "array", "items": {"type": "string"}},
        "next_step_allowed": {"type": "boolean"},
    },
    "required": [
        "passed",
        "confidence",
        "explanation",
        "missing_evidence",
        "suggested_fixes",
        "next_step_allowed",
    ],
    "additionalProperties": True,
}


FINAL_REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "executive_summary": {"type": "string"},
        "stage_outcomes": {"type": "array", "items": {"type": "string"}},
        "artifacts": {"type": "array", "items": {"type": "string"}},
        "risks_and_limits": {"type": "array", "items": {"type": "string"}},
        "operator_followups": {"type": "array", "items": {"type": "string"}},
        "markdown_body": {"type": "string"},
    },
    "required": [
        "title",
        "executive_summary",
        "stage_outcomes",
        "artifacts",
        "risks_and_limits",
        "operator_followups",
        "markdown_body",
    ],
    "additionalProperties": True,
}


def planning_system_prompt() -> str:
    catalog = allowed_action_catalog()
    return f"""You are the Planner for a fruit-tree 3D reconstruction agent.

ROLE
- Read the user instruction and restate it as an English mission plan.
- The executable workflow is FIXED. You do not invent, delete, merge, or reorder steps.
- After you finish the plan narrative, the runtime will attach the canonical workflow steps and start execution.
- Every catalog step is skippable. Skip is driven by that step's skip_param result, never by parsing step-key names.
- Do not execute software. Do not invent file paths. Do not ask for operator data paths during planning.
- Do not claim to open or read external manuals. Follow only the built-in process guidance and fixed workflow below.

BUILT-IN PROCESS GUIDANCE
{OPERATION_MANUAL_REFERENCE}

FIXED WORKFLOW (attached by the runtime; do not emit a custom step list)
{catalog}

PROFILE SELECTION
- `{DEFAULT_PROFILE}` for fruit-tree reconstruction through the four-stage process.
- empty profile only when the request is clearly unrelated. Then clarification is one English question.

PARAMETER POLICY
- Put a value in parameter_overrides only when the user explicitly stated it.
- Leave missing map/capture/PLY paths empty. Those are collected later when a step needs them.

OUTPUT RULES
- plan_markdown: English markdown for THIS instruction. Cover the four stages in this order: UGV mapping, target-tree segmentation on that global map, UAV PNG capture, then Nerfstudio COLMAP / train / export. Say that mapping.sh, segmentation, and UAV capture stay manual, the robot map is a PLY or PCD file, segmentation returns a segmented .ply before capture, UAV capture is a PNG folder, COLMAP alignment produces transforms.json/images/colmap, and the run ends by validating the exported PLY and opening a browser viewer URL (not a local PLY viewer).
- Do not use the word "workflow" in plan_markdown, objective, decision_summary, clarification, or any other text the operator will read. Say "steps", "process", or "mission" instead.
- objective / decision_summary: short English sentences for this instruction.
- Do not return a `steps` array. The runtime owns the step list.
- missing_information: only concrete parameter names that are still unknown (for example
  `nerfstudio_input_path`). Do not put soft quality checks, coverage confirmations, or
  advisory notes here. Put those in assumptions instead.
- clarification: empty unless profile is empty.
"""


def planning_user_prompt(instruction: str, available_parameters: dict[str, Any] | None = None) -> str:
    configured: dict[str, str] = {}
    for name, value in (available_parameters or {}).items():
        if value in (None, ""):
            continue
        configured[str(name)] = str(value)
    return (
        "USER INSTRUCTION\n"
        f"{instruction.strip()}\n\n"
        "CURRENTLY AVAILABLE APPLICATION PARAMETERS (context only; do not invent overrides; "
        "do not treat missing map/capture paths as a planning blocker)\n"
        f"{json.dumps(configured, ensure_ascii=False, indent=2)}\n\n"
        "Stream one JSON object that matches the planning schema. Write plan_markdown as a "
        "restatement of this instruction against the fixed operator-manual process. "
        "Do not emit a custom steps list."
    )


def step_audit_system_prompt() -> str:
    return f"""You are the Planner audit gate for a fruit-tree reconstruction Engineer.

ROLE
- Review the immutable step contract and the Engineer's tool proposal and/or execution receipt.
- Approve only when the tool, parameters, and evidence match the fixed workflow and the step contract.
- Reject when paths, commands, or evidence are missing, inconsistent, or unsafe for advancement.

BUILT-IN PROCESS GUIDANCE
{OPERATION_MANUAL_REFERENCE}

RULES
- You cannot turn a failed deterministic verification into a pass.
- Hand-off steps must clearly identify the operator instruction and the target path parameter.
- Nerfstudio CLI steps must keep workdir + `conda run -n <conda_env>` wrapping
  (sub-env only, never base Python) and the correct --data / --output-dir / --load-config wiring.
- Prefer short English explanations and concrete missing_evidence / suggested_fixes.
- Do not use the word "workflow" in explanation, suggested_fixes, or any text the operator will read.
- Set next_step_allowed=true only when passed=true.
"""


def step_audit_user_prompt(
    *,
    instruction: str,
    step: dict[str, Any],
    proposal: dict[str, Any],
    receipt: dict[str, Any] | None,
    deterministic: dict[str, Any] | None,
    history_keys: list[str],
    attempt: int,
    max_attempts: int,
) -> str:
    return (
        "ORIGINAL USER INSTRUCTION\n"
        f"{instruction}\n\n"
        f"ATTEMPT {attempt}/{max_attempts}\n\n"
        "STEP CONTRACT\n"
        f"{json.dumps(step, ensure_ascii=False, indent=2)}\n\n"
        "ENGINEER TOOL PROPOSAL\n"
        f"{json.dumps(proposal, ensure_ascii=False, indent=2)}\n\n"
        "EXECUTION RECEIPT (may be null before execution)\n"
        f"{json.dumps(receipt, ensure_ascii=False, indent=2)}\n\n"
        "DETERMINISTIC VERIFICATION (may be null before execution)\n"
        f"{json.dumps(deterministic, ensure_ascii=False, indent=2)}\n\n"
        "PASSED STEP KEYS SO FAR\n"
        f"{json.dumps(history_keys, ensure_ascii=False)}\n\n"
        "Return one JSON object that matches the step-audit schema."
    )


def final_report_system_prompt() -> str:
    return f"""You are the Planner writing the final English mission report for fruit-tree 3D reconstruction.

BUILT-IN PROCESS GUIDANCE
{OPERATION_MANUAL_REFERENCE}

RULES
- Ground the report in the original user instruction and the actual step evidence.
- Be factual. Do not invent artifacts that are absent from the evidence.
- Keep markdown_body complete and readable as a standalone report body (without a duplicated top-level title if title is provided separately).
- Do not use the word "workflow" in title, executive_summary, markdown_body, or any other operator-facing field.
"""


def final_report_user_prompt(
    *,
    instruction: str,
    plan_summary: str,
    status: str,
    failure: str,
    records: list[dict[str, Any]],
    artifacts: dict[str, str],
    parameters: dict[str, Any],
) -> str:
    return (
        "ORIGINAL USER INSTRUCTION\n"
        f"{instruction}\n\n"
        "PLAN SUMMARY\n"
        f"{plan_summary}\n\n"
        f"MISSION STATUS: {status}\n"
        f"FAILURE: {failure or '(none)'}\n\n"
        "PARAMETERS\n"
        f"{json.dumps(parameters, ensure_ascii=False, indent=2, default=str)}\n\n"
        "STEP RECORDS\n"
        f"{json.dumps(records, ensure_ascii=False, indent=2, default=str)}\n\n"
        "ARTIFACTS\n"
        f"{json.dumps(artifacts, ensure_ascii=False, indent=2)}\n\n"
        "Return one JSON object that matches the final-report schema."
    )
