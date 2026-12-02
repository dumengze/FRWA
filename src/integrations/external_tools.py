"""Adapters for user-supplied external tools and manual data handoff.

The concrete tools are intentionally configured outside code. A stage can be a
plain CLI command or an MCP bridge that is itself invoked from the terminal. The
adapter only owns a small, stable contract:

1. run the configured command without shell interpolation;
2. collect stdout/stderr, optional JSON manifests, and expected output paths;
3. expose discovered paths as audited parameter updates for downstream steps;
4. pause at an operator handoff boundary until a path is written back.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from string import Formatter
from threading import Event
from typing import Any, Callable, Mapping, Sequence

from src.integrations.command import CommandRunner
from src.models import ExecutionReceipt

_PARAMETER_UPDATE_ALLOWLIST = {
    "nerfstudio_input_path",
    "nerfstudio_output_dir",
    "nerfstudio_training_output_dir",
    "nerfstudio_export_dir",
    "external_tool_output_path",
    "global_map_path",
    "ply_path",
    "segmented_ply_path",
}

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class ExternalToolAdapter:
    def __init__(
        self,
        settings: dict[str, Any],
        runner: CommandRunner,
        run_dir: Path,
        *,
        stop_event: Event | None = None,
        event_callback: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.settings = settings
        self.runner = runner
        self.run_dir = run_dir
        self.stop_event = stop_event or Event()
        self.event_callback = event_callback

    def validate_stage_contract(self, params: dict[str, Any]) -> ExecutionReceipt:
        stage_name = self._stage_name(params)
        spec = self._stage_spec(stage_name)
        if not spec:
            return ExecutionReceipt(
                False,
                False,
                f"External tool stage '{stage_name}' is not configured yet.",
                {"stage": stage_name},
            )
        enabled = bool(spec.get("enabled", True))
        command = spec.get("command")
        if not enabled or not command:
            return ExecutionReceipt(
                False,
                False,
                f"External tool stage '{stage_name}' is present but disabled or empty.",
                {"stage": stage_name, "enabled": enabled},
            )
        if not isinstance(command, list) or not all(str(part).strip() for part in command):
            return ExecutionReceipt(
                False,
                False,
                f"External tool stage '{stage_name}' must define command as a non-empty argument list.",
                {"stage": stage_name},
            )
        mode = str(spec.get("mode", "cli")).strip().lower()
        if mode not in {"cli", "mcp_cli"}:
            return ExecutionReceipt(
                False,
                False,
                f"External tool stage '{stage_name}' has unsupported mode '{mode}'.",
                {"stage": stage_name, "mode": mode},
            )
        return ExecutionReceipt(
            True,
            False,
            f"External tool stage '{stage_name}' has a runnable {mode} contract.",
            {"stage": stage_name, "mode": mode},
        )

    def run_stage(self, params: dict[str, Any], timeout_s: int) -> ExecutionReceipt:
        contract = self.validate_stage_contract(params)
        if not contract.ok:
            return contract
        stage_name = self._stage_name(params)
        spec = self._stage_spec(stage_name)
        mode = str(spec.get("mode", "cli")).strip().lower()
        context = self._context(params, stage_name)
        command = self._expand_argv(spec.get("command") or [], context)
        cwd = self._expand_text(str(spec.get("cwd", "") or ""), context) or None
        timeout = int(spec.get("timeout_s") or timeout_s or 3600)
        label = f"external_{stage_name}"
        if self.runner.dry_run:
            evidence = {
                "stage": stage_name,
                "mode": mode,
                "argv": command,
                "cwd": cwd or "",
                "dry_run": True,
            }
            return ExecutionReceipt(True, False, "Simulation constructed the external-tool command.", evidence)

        result = self.runner.run(command, cwd=cwd, timeout_s=timeout, label=label)
        evidence: dict[str, Any] = {
            "stage": stage_name,
            "mode": mode,
            "argv": list(result.argv),
            "cwd": cwd or "",
            "returncode": result.returncode,
            "timed_out": result.timed_out,
            "cancelled": result.cancelled,
            "duration_s": result.duration_s,
            "log_path": result.log_path,
        }
        if not result.ok:
            return ExecutionReceipt(
                False,
                True,
                f"External tool stage '{stage_name}' failed with return code {result.returncode}.",
                evidence,
            )

        manifest = self._load_manifest(spec, context, result.stdout)
        outputs = self._collect_outputs(spec, context, manifest)
        updates = self._collect_parameter_updates(spec, manifest, outputs)
        evidence.update({"manifest": manifest, "outputs": outputs, "parameter_updates": updates})
        return ExecutionReceipt(
            True,
            True,
            f"External tool stage '{stage_name}' completed and produced audited outputs.",
            evidence,
        )

    def wait_for_manual_data_path(self, params: dict[str, Any], timeout_s: int) -> ExecutionReceipt:
        target_param = str(params.get("manual_handoff_target_param") or "nerfstudio_input_path")
        if target_param not in _PARAMETER_UPDATE_ALLOWLIST:
            return ExecutionReceipt(
                False,
                False,
                f"Manual handoff target parameter '{target_param}' is not allowed.",
                {"target_param": target_param},
            )
        current = str(params.get(target_param) or "").strip()
        if current:
            existing = Path(current).expanduser()
            if existing.exists():
                return ExecutionReceipt(
                    True,
                    False,
                    f"Existing `{target_param}` path is valid.",
                    {
                        "target_param": target_param,
                        "input_path": str(existing),
                        "parameter_updates": {target_param: str(existing)},
                        "already_present": True,
                    },
                )
        handoff_dir = self.run_dir / "handoff" / target_param
        handoff_dir.mkdir(parents=True, exist_ok=True)
        readme = handoff_dir / "README_manual_data_handoff.md"
        path_file = handoff_dir / "resume_path.txt"
        json_file = handoff_dir / "resume.json"
        if not path_file.exists():
            path_file.write_text("", encoding="utf-8")
        if not json_file.exists():
            json_file.write_text(
                json.dumps({"parameter_updates": {target_param: ""}}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        readme.write_text(
            "# Manual data handoff\n\n"
            "The run is paused for the operator.\n\n"
            "1. Finish the external software or data export.\n"
            "2. Put the video file path or image-directory path into `resume_path.txt`, or fill `resume.json`.\n"
            "3. The agent will validate the path and continue automatically.\n\n"
            f"Target runtime parameter: `{target_param}`\n",
            encoding="utf-8",
        )
        self._emit(
            "handoff_waiting",
            "Paused for manual data handoff. Write the returned data path into resume_path.txt or resume.json.",
            {"handoff_dir": str(handoff_dir), "target_param": target_param},
        )
        if self.runner.dry_run:
            current = str(params.get(target_param) or "")
            evidence = {
                "dry_run": True,
                "handoff_dir": str(handoff_dir),
                "parameter_updates": {target_param: current} if current else {},
                "input_path": current,
            }
            return ExecutionReceipt(True, False, "Simulation created the manual handoff request.", evidence)

        deadline = None
        configured = int(params.get("manual_handoff_timeout_s") or 0)
        if timeout_s > 0 or configured > 0:
            deadline = time.monotonic() + float(configured or timeout_s)
        poll_s = float(params.get("manual_handoff_poll_s") or 1.0)
        last_reason = "No path has been supplied yet."
        while not self.stop_event.is_set():
            candidate, source = self._read_handoff_path(path_file, json_file, target_param)
            if candidate:
                path = Path(candidate).expanduser()
                if path.exists():
                    evidence = {
                        "handoff_dir": str(handoff_dir),
                        "source": source,
                        "input_path": str(path),
                        "parameter_updates": {target_param: str(path)},
                    }
                    return ExecutionReceipt(True, False, "Manual handoff path received.", evidence)
                last_reason = f"The supplied path does not exist: {path}"
                self._emit(
                    "handoff_path_invalid",
                    last_reason,
                    {"handoff_dir": str(handoff_dir), "path": str(path)},
                )
            if deadline is not None and time.monotonic() >= deadline:
                return ExecutionReceipt(
                    False,
                    False,
                    "Manual data handoff timed out before a valid path was supplied.",
                    {"handoff_dir": str(handoff_dir), "reason": last_reason, "timed_out": True},
                )
            time.sleep(max(0.2, poll_s))
        return ExecutionReceipt(
            False,
            False,
            "Manual data handoff was stopped by the operator.",
            {"handoff_dir": str(handoff_dir), "cancelled": True},
        )

    def _emit(self, event_type: str, message: str, data: dict[str, Any]) -> None:
        if self.event_callback:
            self.event_callback(event_type, message, data)

    def _stage_name(self, params: Mapping[str, Any]) -> str:
        return str(params.get("external_tool_stage") or "preprocess").strip() or "preprocess"

    def _stage_spec(self, stage_name: str) -> dict[str, Any]:
        stages = self.settings.get("external_tools", {}).get("stages", {})
        spec = stages.get(stage_name, {}) if isinstance(stages, dict) else {}
        return dict(spec) if isinstance(spec, dict) else {}

    def _context(self, params: Mapping[str, Any], stage_name: str) -> dict[str, Any]:
        context = {str(key): value for key, value in params.items()}
        context.update({"run_dir": str(self.run_dir), "stage": stage_name, "cwd": os.getcwd()})
        return context

    def _expand_argv(self, argv: Sequence[Any], context: Mapping[str, Any]) -> list[str]:
        return [self._expand_text(str(part), context) for part in argv]

    @staticmethod
    def _expand_text(text: str, context: Mapping[str, Any]) -> str:
        names = {field_name for _, field_name, _, _ in Formatter().parse(text) if field_name}
        values = {name: str(context.get(name, "")) for name in names}
        return text.format(**values)

    def _load_manifest(
        self, spec: Mapping[str, Any], context: Mapping[str, Any], stdout: str
    ) -> dict[str, Any]:
        manifest_path = str(spec.get("result_json_path") or "").strip()
        if manifest_path:
            path = Path(self._expand_text(manifest_path, context)).expanduser()
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {"value": data}
        parsed = self._parse_json_object(stdout)
        return parsed if parsed else {}

    @staticmethod
    def _parse_json_object(text: str) -> dict[str, Any]:
        matches = list(_JSON_OBJECT.finditer(text or ""))
        for match in reversed(matches):
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
        return {}

    def _collect_outputs(
        self,
        spec: Mapping[str, Any],
        context: Mapping[str, Any],
        manifest: Mapping[str, Any],
    ) -> dict[str, str]:
        outputs: dict[str, str] = {}
        manifest_outputs = manifest.get("outputs")
        if isinstance(manifest_outputs, dict):
            for key, value in manifest_outputs.items():
                if value:
                    outputs[str(key)] = str(value)
        for item in spec.get("expected_outputs") or []:
            if isinstance(item, str):
                key = Path(item).stem or "output"
                raw_path = item
            elif isinstance(item, dict):
                key = str(item.get("name") or item.get("param") or "output")
                raw_path = str(item.get("path") or "")
            else:
                continue
            if not raw_path:
                continue
            path = Path(self._expand_text(raw_path, context)).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"Expected external-tool output was not created: {path}")
            outputs[key] = str(path)
        return outputs

    def _collect_parameter_updates(
        self,
        spec: Mapping[str, Any],
        manifest: Mapping[str, Any],
        outputs: Mapping[str, str],
    ) -> dict[str, str]:
        updates: dict[str, str] = {}
        raw_updates = manifest.get("parameter_updates")
        if isinstance(raw_updates, dict):
            for key, value in raw_updates.items():
                if key in _PARAMETER_UPDATE_ALLOWLIST and value:
                    updates[str(key)] = str(value)
        mappings = spec.get("output_parameter_map") or {}
        if isinstance(mappings, dict):
            for output_key, param_name in mappings.items():
                if param_name in _PARAMETER_UPDATE_ALLOWLIST and output_key in outputs:
                    updates[str(param_name)] = str(outputs[str(output_key)])
        output_param = str(spec.get("output_path_param") or "").strip()
        if output_param in _PARAMETER_UPDATE_ALLOWLIST and outputs:
            first = next(iter(outputs.values()))
            updates[output_param] = str(first)
        return updates

    @staticmethod
    def _read_handoff_path(
        path_file: Path, json_file: Path, target_param: str
    ) -> tuple[str, str]:
        text = path_file.read_text(encoding="utf-8", errors="replace").strip()
        if text and not text.startswith("#"):
            return text.strip().strip('"'), str(path_file)
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return "", ""
        if isinstance(data, dict):
            updates = data.get("parameter_updates")
            if isinstance(updates, dict) and updates.get(target_param):
                return str(updates[target_param]).strip().strip('"'), str(json_file)
            if data.get(target_param):
                return str(data[target_param]).strip().strip('"'), str(json_file)
        return "", ""
