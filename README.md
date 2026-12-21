<div align="center">

# Embodied Hygiene Inspection

### Zero-shot mobile swabbing in poultry processing facilities with vision-language foundation models

[![ROS Noetic](https://img.shields.io/badge/ROS-Noetic-22314E?logo=ros)](http://wiki.ros.org/noetic)
[![Python](https://img.shields.io/badge/Python-3.8%20%7C%203.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![VLM](https://img.shields.io/badge/VLM-Claude%20Opus%205.5-D97757)](https://www.anthropic.com/claude)
[![Robot](https://img.shields.io/badge/Robot-Husky%20%2B%20UR5e-F2A900)](#hardware)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Chaitanya Pallerla<sup>1,†</sup> · Shiva Paudel<sup>1,†</sup> · Dongyi Wang<sup>1,2,*</sup>**

<sup>1</sup>University of Arkansas &nbsp; <sup>†</sup>Equal contribution &nbsp; <sup>*</sup>Corresponding author

<img src="paper_metrics/figs_vlm_correction/spot3_vlm_correction_touch.png" width="95%" alt="VLM-corrected swab touch on a table leg"/>
<br/><sub>One swab stop from the field run: the map target lands off the leg, the VLM moves it onto the leg in the live image, and the swab touches it.</sub>

</div>

---

## Overview

Environmental swabbing is how poultry plants verify that sanitation worked, yet technicians still pick the
swab sites and collect the samples by hand. This repository contains the code and field data for a
**mobile swabbing robot** that

1. **maps** a pilot-scale poultry processing plant with RTAB-Map,
2. asks a **vision-language model (VLM)** to label every surface and rate its hygiene risk, with **no task-specific training**,
3. ranks the **reachable high-risk sites** for a mobile manipulator, and
4. at every stop **corrects the 3D target in the live camera image** before the swab touches the surface.

The last step matters. Wet, reflective stainless steel corrupts depth, and equipment moves between visits, so
a target taken from the map alone can miss the real surface by centimeters or even meters.

---

## Repository layout

```text
embodied-hygiene-inspection/
├── swab_new/                 # Offline pipeline: map -> segments -> VLM labels -> risk -> reachability -> plan
│   ├── scripts/              #   s1 ... s10 pipeline stages, arm_touch.py (real UR5e touch), claude_agents.py
│   ├── urdf/                 #   Husky + UR5e robot description used for reachability
│   └── data/                 #   Segments, VLM labels, candidates, ranked spots, swab plan, occupancy grid
├── nav_new/                  # Navigation on the saved map (move_base, depth obstacle layer, cmd_vel guard)
│   ├── config/               #   Costmaps, planner, waypoints, routes to each swab spot, RViz config
│   └── runs/                 #   Day-1 and day-2 runs: events, mission logs, per-touch records and images
├── manual_mapping/           # Joystick mapping into a new RTAB-Map database
├── husky_arm/                # Arm travel-pose safety gate
├── swab_day2/                # Day-2 field tools and the recorded session (spots, routes, evaluation bundles)
└── paper_metrics/            # Metrics, baselines (PIVOT, MOKA, VoxPoser, ReKep) and their recorded outputs
    ├── day2/                 #   Day-2 versions of every metric and baseline script
    ├── out/  out_day2/       #   Recorded results: metrics.json, touches.csv, baseline states, comparison images
    ├── figs_vlm_correction/  #   Per-stop correction summaries
    └── map_figs/             #   Map rendering scripts
```

### Pipeline stages (`swab_new/scripts`)

| Stage | Script | What it does |
|---|---|---|
| 1-2 | `s1_map_and_segment.py` | Floor fit, traversability grid and geometric segmentation of the dense cloud |
| 3 | `s3_set_of_marks.py` | Projects each 3D segment into RGB keyframes as numbered marks (Set-of-Marks prompting) |
| 4 | `s4_session_vlm_labels.py` · `claude_agents.py` | VLM labels each segment with a class and a hygiene risk |
| 5 | `s5_reachability.py` | Candidate swab spots and UR5e reachability from the mobile base |
| 6 | `s6_decision_engine.py` | Risk-based ranking and route-aware choice of swab spots |
| 7 | `s7_rviz_sim_node.py` | RViz simulation of the mission |
| 8-10 | `s8_*`, `s9_web_export.py`, `s10_annotated_frames.py` | Figures, web export, annotated frames |
| Field | `arm_touch.py` | Step-by-step touch on the real UR5e with live target correction and VLM check |

---

## Hardware

| Component | Model |
|---|---|
| Mobile base | [Clearpath Husky A200](https://clearpathrobotics.com/husky-unmanned-ground-vehicle-robot/) |
| Manipulator | [Universal Robots UR5e](https://www.universal-robots.com/products/ur5e/) with an OnRobot RG2-FT gripper holding a sponge swab |
| RGB-D camera | [Intel RealSense D435i](https://www.intelrealsense.com/depth-camera-d435i/) (wrist mounted) |
| Lidar | Hokuyo UST-10LX 2D lidar at the front of the base |
| Software | Ubuntu 20.04, [ROS Noetic](http://wiki.ros.org/noetic), [RTAB-Map](https://introlab.github.io/rtabmap/), move_base |

---

## Robot and navigation parameters

All values below are the ones used in the field runs. The plant floor has very high friction, so the robot
**never turns in place, never reverses, and only makes slow, wide turns**. These rules are set in the planner
and enforced a second time by `nav_new/cmd_vel_guard.py`.

<details open>
<summary><b>Costmaps</b> &nbsp; <code>nav_new/config/costmap_common.yaml</code>, <code>costmap_global.yaml</code>, <code>costmap_local.yaml</code></summary>

| Parameter | Value | Note |
|---|---|---|
| `footprint` | 1.04 x 0.74 m box plus a 0.23 m nose | Husky 0.99 x 0.67 m with margin; the nose covers the swab tool on the arm (tip 0.66-0.70 m ahead) |
| `footprint_padding` | 0.0 m | |
| `resolution` | 0.05 m | |
| `inflation_radius` | **0.45 m** | global and local costmaps |
| `cost_scaling_factor` | 5.0 | global and local costmaps |
| Obstacle sources | front lidar, camera obstacles, camera floor | the camera floor source only clears cells, so moved objects disappear |
| Lidar `obstacle_range` / `raytrace_range` | 2.0 m / 3.0 m | sloped floors near drains hit the 0.19 m high lidar at about 2.3 m |
| Camera `obstacle_range` / `raytrace_range` | 3.5 m / 4.0 m | |
| Global costmap | static map + obstacles + inflation, 1 Hz, frame `map` | live objects also enter the global plan |
| Local costmap | 8 x 8 m rolling window, 5 Hz update, 2 Hz publish, frame `odom` | |
| `transform_tolerance` | 1.0 s | |

</details>

<details open>
<summary><b>Planner</b> &nbsp; <code>nav_new/config/move_base_nospin.yaml</code> (global: NavfnROS, local: DWAPlannerROS)</summary>

| Parameter | Value | Note |
|---|---|---|
| `max_vel_x` / `min_vel_x` | 0.30 / **0.08 m/s** | every trajectory moves forward, so no spin and no reverse |
| `max_vel_theta` | 0.20 rad/s | gentle turns |
| `acc_lim_x` / `acc_lim_theta` | 0.30 m/s² / 0.40 rad/s² | soft starts and stops |
| `xy_goal_tolerance` / `yaw_goal_tolerance` | 0.50 m / 3.14 rad | no final rotation to match a heading |
| `sim_time`, `vx_samples`, `vth_samples` | 3.0 s, 12, 21 | longer horizon for slow arcs |
| `path_distance_bias` / `goal_distance_bias` / `occdist_scale` | 32.0 / 20.0 / 0.3 | |
| `controller_frequency` / `planner_frequency` | 5.0 Hz / 0.5 Hz | the global path is re-planned every 2 s |
| `clearing_rotation_allowed` | false | recovery clears the costmap only (3.0 m, then 1.0 m) |
| NavfnROS `default_tolerance` | 0.30 m | `allow_unknown: true` |

</details>

<details open>
<summary><b>Velocity safety guard</b> &nbsp; <code>nav_new/cmd_vel_guard.py</code></summary>

| Rule | Value |
|---|---|
| Maximum forward speed | 0.30 m/s, forward only |
| No turning below | 0.06 m/s forward speed |
| Maximum turn rate / minimum turning radius | 0.20 rad/s / 0.75 m |
| Acceleration (normal / safety stop) | 0.30 m/s², 0.40 rad/s² / 0.50 m/s² |
| Drives only when | the mission has armed it **and** the arm is in its travel pose |
| Stale command | older than 0.5 s, the robot ramps to a stop |
| Rate | 20 Hz; the joystick always overrides |

</details>

<details>
<summary><b>Camera obstacle layer</b> &nbsp; <code>nav_new/depth_obstacles.py</code></summary>

| Parameter | Value |
|---|---|
| Camera mount (measured from the floor) | 0.853 m above floor, pitch 5.16° down, roll -0.64° |
| Depth range used | 0.60-4.0 m (closer points are the robot and the swab tool) |
| Obstacle band | 0.25-1.0 m above the floor, within 2.5 m |
| Floor band (clearing) | ±0.12 m |
| Rate | 5 Hz |

</details>

<details>
<summary><b>Localization (RTAB-Map)</b> &nbsp; <code>nav_new/nav_new.launch</code></summary>

| Parameter | Value |
|---|---|
| Mode | localization only on the saved map (`Mem/IncrementalMemory false`) |
| Sensors | RealSense RGB-D, front lidar scan, wheel and IMU odometry (`/odometry/filtered`) |
| Registration | visual + ICP (`Reg/Strategy 2`), 3 DoF, ICP voxel 0.05 m, max correspondence 0.5 m |
| Detection rate | 1.5 Hz |
| Occupancy grid | 3D, 0.05 m cells, range 0.45-15 m, obstacles up to 1.5 m |

</details>

<details>
<summary><b>Arm and swab</b> &nbsp; <code>swab_new/scripts/swab_common.py</code>, <code>arm_touch.py</code>, <code>husky_arm/poses/travel_pose.yaml</code></summary>

| Parameter | Value |
|---|---|
| Swab tip beyond the UR5e tool flange | 0.23 m (measured) |
| Swab area template | 10 x 10 cm |
| UR5e nominal reach used for planning | 0.85 m |
| Base clearance in the planning grid | 0.45 m, 0.05 m cells |
| Joint speed during touch moves | 0.25 rad/s |
| Travel pose (deg, shoulder pan to wrist 3) | 46.2, -155.6, 157.4, -181.7, -90.7, -182.1 |

</details>

---

## Getting started

### 1. Clone and install

```bash
git clone https://github.com/<your-org>/embodied-hygiene-inspection.git
cd embodied-hygiene-inspection
pip install -r requirements.txt            # analysis, metrics, figures (Python 3.8, ROS Noetic system Python works)
```

Optional extras:

```bash
pip install -r requirements-baselines.txt  # perception models for the VoxPoser / MOKA / ReKep baselines
pip install anthropic                      # live VLM calls through claude_agents.py (Python >= 3.10)
```

All scripts find the repository root on their own. To keep data somewhere else, set
`export SWAB_ROOT=/path/to/embodied-hygiene-inspection`.

### 2. Reproduce the metrics from the recorded data (no robot needed)

```bash
source /opt/ros/noetic/setup.bash
python3 paper_metrics/compile_comparison.py               # baseline comparison table, day 1 (4 scenes)
python3 paper_metrics/day2/compile_comparison_day2.py     # day 2 (7 scenes) and the combined 11-scene table
```

The recorded results are already in `paper_metrics/out/` and `paper_metrics/out_day2/` (`metrics.md`, `touches.csv`,
baseline states and comparison images), so you can also read them directly.
Recomputing the navigation and touch metrics from scratch (`compute_metrics.py`, `day2/compute_metrics_day2.py`)
reads the ROS bag files, which are part of the full data bundle (see [Data](#data)).

### 3. Run the offline planning pipeline

```bash
cd swab_new/scripts
python3 s5_reachability.py
python3 s6_decision_engine.py
python3 s7_rviz_sim_node.py                              # RViz mission preview (needs a running roscore)
```

Stages 1-3 need the dense point cloud `proc_cloud.ply` from the full data bundle.
The VLM labels used in the field runs are stored in `swab_new/data/vlm_labels.json`, so stages 5-10 run without any API call.

### 4. Deploy on the robot (overview)

```bash
cp robot_env.example.bash robot_env.bash        # fill in your own ROS master and robot address (never commit it)
manual_mapping/start_mapping.sh                 # 1. drive the plant with the joystick and save a new map
export MAP_DB=/path/to/new_map.db
nav_new/start_nav.sh                            # 2. start localization and navigation (robot stays still)
nav_new/go.sh                                   # 3. start the mission
python3 swab_new/scripts/arm_touch.py ...       # 4. swab touch at each stop with live correction
nav_new/stop.sh                                 #    stop; nav_new/stop.sh --all ends everything
```

> **Safety.** The navigation stack does not move the robot until `go.sh` runs, the robot is localized and
> `husky_arm/check_travel_pose.py` confirms the arm is in its travel pose. `nav_new/cmd_vel_guard.py` is the
> last speed and obstacle check before `/cmd_vel`. Always keep an operator with an emergency stop near the robot.

---

## Data

| Included in this repository | Where |
|---|---|
| Segment table, VLM labels, risk ranking, candidates, swab plan, 2D grid | `swab_new/data/` |
| Day-1 and day-2 run events, mission logs and per-touch records with images | `nav_new/runs/` |
| Day-2 session: chosen spots, routes, evaluation bundles per spot | `swab_day2/2026-12-01/` |
| Metrics, baseline outputs, comparison images, VLM query and answer records | `paper_metrics/out/`, `paper_metrics/out_day2/` |

| Larger files, available on request or from the archive linked at publication | Size |
|---|---|
| Dense point cloud of the plant (`proc_cloud.ply`) | ~130 MB |
| RTAB-Map database of the plant | large |
| ROS bag files of the runs (`eval.bag`, teleoperation bags) | large |
| Day-2 camera frames captured every 20 s | ~170 MB |

Each folder in `swab_day2/2026-12-01/bundles/` holds the saved inputs and the known-correct answer for one swab
spot, so **other models can be tested on exactly the same scenes**.

---

## Models and baselines

This work does not retrain any model. It uses, compares against, or re-implements the following.
Please cite and follow the license of each original project.

| Role | Model or method | Link |
|---|---|---|
| VLM for labelling, risk rating and target correction | Claude Opus 5.5 (`claude-opus-5-5`) | [anthropic.com/claude](https://www.anthropic.com/claude) · [API docs](https://docs.anthropic.com/) |
| Baseline | PIVOT (Nasiriany et al., 2024) | [pivot-prompt.github.io](https://pivot-prompt.github.io/) |
| Baseline | MOKA (Liu et al., 2024) | [moka-manipulation.github.io](https://moka-manipulation.github.io/) |
| Baseline | VoxPoser (Huang et al., 2023) | [voxposer.github.io](https://voxposer.github.io/) |
| Baseline | ReKep (Huang et al., 2024) | [rekep-robot.github.io](https://rekep-robot.github.io/) |
| Open-vocabulary detection | Grounding DINO (tiny) | [IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) · [HF model](https://huggingface.co/IDEA-Research/grounding-dino-tiny) |
| Open-vocabulary detection | OWL-ViT (B/32) | [HF model](https://huggingface.co/google/owlvit-base-patch32) |
| Segmentation | Segment Anything (ViT-B) | [segment-anything.com](https://segment-anything.com/) · [HF model](https://huggingface.co/facebook/sam-vit-base) |
| Visual features (ReKep keypoints) | DINOv2 (small) | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) · [HF model](https://huggingface.co/facebook/dinov2-small) |
| Mapping and localization | RTAB-Map | [introlab.github.io/rtabmap](https://introlab.github.io/rtabmap/) |

The baselines are re-implemented here for the **target-selection stage only**, on the same recorded scenes and with
the same VLM (the published methods used GPT-4, GPT-4V or GPT-4o), so the comparison isolates how each method chooses the point to touch. The VLM queries and answers
for every method are stored with the results, so the comparison can be checked without new API calls.

---

## Results gallery

<table>
<tr>
<td width="50%"><img src="nav_new/config/waypoints_loop.png" alt="Navigation loop on the plant map"/><br/><sub>Forward-only navigation loop on the plant map (20 waypoints, 50.4 m)</sub></td>
<td width="50%"><img src="paper_metrics/out/point_methods_legend/spot1.jpg" alt="Baseline comparison at a trench drain"/><br/><sub>Target chosen by each method at a trench drain; green marks the real swab contact</sub></td>
</tr>
<tr>
<td colspan="2"><img src="paper_metrics/out_day2/map_change/stop6_drum_v2.png" alt="Drum moved overnight"/><br/><sub>Day 2: a defeathering drum moved about 2 m overnight, so the day-1 map no longer matches the live view</sub></td>
</tr>
</table>

---

## Acknowledgments

This work was supported by the USDA National Institute of Food and Agriculture (award 2023-70442-39232).

## License

Released under the [MIT License](LICENSE). The third-party models and baselines listed above keep their own licenses.
