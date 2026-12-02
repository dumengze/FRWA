# Architecture

FRWA (Fruit-tree Reconstruction Workflow Agent) is a dual-agent reconstruction runtime:

1. **Planner** (`PlannerAgent`) — restates the operator instruction, audits Engineer proposals/receipts, writes the final report.
2. **Engineer** (`EngineerAgent`) — proposes and runs CLI / handoff actions for each fixed catalog step.
3. **StepVerifier** — deterministic gates on paths, pose counts, and artifacts.
4. **WorkflowEngine** — advances the fixed step list in `src/workflow_catalog.py`.

Data flow for the reference demo:

```text
global map (.ply/.pcd)
        → segmented tree (.ply)
        → UAV PNG folder
        → ns-process-data (COLMAP)
        → ns-train nerfacto
        → ns-export pointcloud
        → ns-viewer (browser URL)
```

Configuration defaults live in `config/settings.yaml`. Machine-specific paths belong in `config/settings.local.yaml` (gitignored).
