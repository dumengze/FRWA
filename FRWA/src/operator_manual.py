"""Built-in process guidance distilled for local Planner prompts.

`task/` materials are a design-time reference used when writing this digest and
the workflow catalog. At runtime the Planner follows only the guidance baked
into the local prompts.
"""

from __future__ import annotations

OPERATION_MANUAL_REFERENCE = """
FOUR-STAGE FRUIT-TREE RECONSTRUCTION PROCESS
1. UGV global map and target-tree segmentation:
   - The operator starts task/mapping.sh offline on the robot host.
   - After mapping finishes, the operator returns a .ply or .pcd point-cloud file path.
   - Skip mapping by supplying an existing .ply or .pcd map file.
   - Target-tree segmentation uses that global map, before UAV capture:
       The operator finishes segmentation offline and returns a segmented .ply file
       (for example tree_segment.ply).
       Skip segmentation by supplying an existing segmented .ply file.
2. UAV image acquisition:
   - The operator finishes UAV PNG capture offline.
   - Output is a folder of many sequential PNG frames (for example frame_00001.png, ...).
   - Skip capture by supplying an existing PNG folder.
3. NeRF-based 3D fruit-tree reconstruction (Nerfstudio CLI):
   - Nerfstudio workdir must be the repo root that contains data/, exports/, outputs/
     (not the nested package folder unless that folder itself holds data/).
   - Run CLI inside the named conda env (example: nerfstudio) via:
     `conda run --no-capture-output -n nerfstudio --cwd <nerfstudio_repo_root> <cli>`
   - COLMAP / pose estimation:
     ns-process-data images --data <png_or_video> --output-dir <processed_dir>
     If matched poses are too few, stop before training. The Planner reads pose_count.
   - Alignment output typically includes:
       transforms.json, sparse_pc.ply, colmap/, and images/images_2/images_4/images_8/.
   - ns-train nerfacto --data <processed_dir>
   - When training succeeds, Nerfacto prints a local viewer URL for the Results panel.
   - ns-export pointcloud for the reconstruction PLY (typically point_cloud.ply).
   - If a CLI call fails because of a wrong path, freeze and ask the operator for the correct path.
4. Result validation and visualization:
   - Validate the exported reconstruction PLY: header, vertex count, file size, and output validity.
   - Start ns-viewer from the trained config.yml and open the localhost viewer URL in the browser.

DOMAIN CONTEXT
- Prefer canopy radial working distance greater than 1.5 m when discussing flight safety in reports.
- Reconstruction quality depends on sufficient multi-view coverage and COLMAP pose quality.
""".strip()
