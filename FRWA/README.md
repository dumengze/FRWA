# FRWA

Fruit-tree Reconstruction Workflow Agent. A local Windows application that runs one fruit-tree 3D reconstruction mission from a natural-language instruction: operator handoffs, Nerfstudio, and a browser viewer.

The Planner writes and audits the plan. The Engineer executes each fixed step. Results are written to `runs/<mission_id>/`.

## Abstract

Accurate 3D fruit tree characterization is essential for precision agriculture but challenged by canopy variability and occlusion. Here, we present an adaptive UAV-based multi-view image acquisition approach and a large language model-based agent for automated orchard mapping, image acquisition, and reconstruction. Our approach adapts viewpoints and flight paths to canopy structures and environmental changes while considering rotor downwash, acquisition costs, and flight safety. Orchard experiments show superior novel-view rendering quality over five comparison methods (PSNR: 27.01 dB; SSIM: 0.853; LPIPS: 0.247). Online path replanning reduces target occlusion from 22.35–29.08% to 0.90–1.29%. The agent orchestrates a four-stage, 12-step workflow, enabling detailed 3D phenotyping of diverse fruit trees in complex environments.

## Overview

![A fruit-tree 3D reconstruction approach for real-world orchards. Panels show UGV mapping, offline viewpoint planning (FAVP), online path replanning (FPRP), and the FRWA agent.](figure/1.png)

## Workflow

1. Accept a global map (`.ply` or `.pcd`).
2. Accept a segmented target-tree `.ply`.
3. Accept a UAV image folder.
4. Estimate poses with `ns-process-data`, then train with `ns-train nerfacto`.
5. Export `point_cloud.ply`, verify it, and open `ns-viewer`.

Step definitions are in `src/workflow_catalog.py`. See `docs/ARCHITECTURE.md` for the runtime.

## Requirements

- Windows 10 or 11
- Anaconda or Miniconda
- [Ollama](https://ollama.com/) with `qwen3:8b`
- A Nerfstudio Conda environment (default name `nerfstudio`) and a Nerfstudio checkout whose root contains `data/`, `exports/`, and `outputs/`
- An NVIDIA GPU for training

## Install

From an Anaconda Prompt, at the repository root:

```powershell
scripts\setup_py311_cuda128.bat
```

The script creates the Conda environment `frwa-py311-cuda128` (Python 3.11) and installs `requirements.txt`. Recreate it with `scripts\rebuild_clean_py311_cuda128.bat`.

## Run

```powershell
scripts\start_agent_py311.bat
```

Headless dry run, without executing reconstruction commands:

```powershell
conda activate frwa-py311-cuda128
python app.py --headless --dry-run --instruction "Reconstruct one fruit tree and open the Nerfstudio viewer."
```

## Configuration

Defaults are in `config/settings.yaml`. Paths for this machine belong in `config/settings.local.yaml` (gitignored), including values saved from the System page.

| Key | Purpose |
| --- | --- |
| `models.text_llm` | Planner model. Default is Ollama `qwen3:8b` at `http://127.0.0.1:11434`. |
| `nerfstudio.conda_env` | Environment used for `ns-*` commands. |
| `nerfstudio.workdir` | Nerfstudio repository root. |
| `workflow.defaults` | Path prefills and verification thresholds. |

## Tests

```powershell
conda activate frwa-py311-cuda128
python -m pytest -q
python scripts\repo_audit.py
```

## Layout

```text
app.py            GUI and headless entry point
config/           Default settings
src/              Planner, Engineer, workflow engine, and UI
scripts/          Setup, launch, and checks
tests/            Pytest suite
docs/             Architecture notes
task/             Operator-side mapping script
runs/             Generated mission output
```
