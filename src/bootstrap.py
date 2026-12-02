"""Composition root. Runtime objects are created once for each mission."""

from __future__ import annotations

from pathlib import Path
from threading import Event
from typing import Any, Callable

from src.agents.engineer import EngineerAgent
from src.agents.planner import PlannerAgent
from src.agents.step_verifier import StepVerifier
from src.config import load_settings
from src.engine import WorkflowEngine
from src.events import EventSink, RuntimeEvent
from src.integrations.command import CommandRunner
from src.integrations.external_tools import ExternalToolAdapter
from src.integrations.nerfstudio import NerfstudioAdapter
from src.model_clients import OllamaClient, OpenAICompatibleClient


def make_model(config: dict) -> Any:
    """Build one local model client from a role-specific configuration block.

    Supported providers:
    - ``ollama`` for `/api/chat`.
    - ``vllm`` or ``openai_compatible`` for local `/v1/chat/completions`.
    """
    provider = str(config.get("provider", "ollama")).strip().lower()
    if provider in {"vllm", "openai", "openai_compatible", "openai-compatible"}:
        return OpenAICompatibleClient(
            endpoint=str(config.get("endpoint") or config.get("base_url") or "http://127.0.0.1:8000/v1"),
            model=str(config.get("model", "")),
            timeout=int(config.get("timeout", 120)),
            api_key=str(config.get("api_key", "EMPTY")),
            num_ctx=int(config.get("num_ctx", 8192)),
            max_tokens=int(config.get("max_tokens", 2048)),
        )
    return OllamaClient(
        endpoint=str(config.get("endpoint") or config.get("base_url") or "http://127.0.0.1:11434"),
        model=str(config.get("model", "")),
        timeout=int(config.get("timeout", 120)),
        keep_alive=config.get("keep_alive", "10m"),
        num_ctx=int(config.get("num_ctx", 8192)),
    )


def build_engine(
    project_root: Path,
    run_dir: Path,
    *,
    dry_run: bool,
    event_callback: Callable[[RuntimeEvent], None] | None = None,
    stop_event: Event | None = None,
) -> tuple[WorkflowEngine, dict, Any]:
    settings = load_settings(project_root)
    run_dir.mkdir(parents=True, exist_ok=True)
    stop = stop_event or Event()
    events = EventSink(callback=event_callback, audit_path=run_dir / "audit.jsonl")

    text_model = make_model(settings.get("models", {}).get("text_llm", {}))

    command_step_keys = {
        "environment": "nerfstudio.environment",
        "process_data": "nerfstudio.process",
        "train_nerfacto": "nerfstudio.train",
        "export_pointcloud": "nerfstudio.export",
        "start_viewer": "result.visualize",
    }

    def command_output(label: str, stream: str, text: str) -> None:
        events.emit(
            "command_output",
            text,
            step_key=command_step_keys.get(label, label),
            data={"stream": stream, "label": label},
            audit=False,
        )

    runner = CommandRunner(
        run_dir,
        dry_run=dry_run,
        stop_event=stop,
        output_callback=command_output,
    )
    nerfstudio = NerfstudioAdapter(runner)

    def external_event(event_type: str, message: str, data: dict[str, Any]) -> None:
        events.emit(
            event_type,
            message,
            step_key=str(data.get("step_key", "")),
            data=data,
        )

    handoff = ExternalToolAdapter(
        settings,
        runner,
        run_dir,
        stop_event=stop,
        event_callback=external_event,
    )
    engineer = EngineerAgent(nerfstudio, handoff)
    planner = PlannerAgent(text_model, settings)
    verifier = StepVerifier(nerfstudio, dry_run=dry_run)
    engine = WorkflowEngine(
        engineer,
        planner,
        verifier,
        events,
        run_dir,
        dry_run=dry_run,
        stop_event=stop,
        settings=settings,
    )
    return engine, settings, text_model
