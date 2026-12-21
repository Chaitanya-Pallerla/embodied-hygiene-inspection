#!/usr/bin/env python3
"""Evaluation bundle per swab spot (2026-12-01): the saved inputs + the known-correct answers, so other models
(PIVOT, MOKA, VoxPoser, ReKep, other VLMs/LLMs) can later be given the same images and scored on both the spot choice
and the geometry ("math"): pixel -> 3D, base_link -> map, target -> IK / approach, and where the swab really touched.

  make_bundle.py ID            -> swab_day2/<day>/bundles/<ID>/ {images, depth, ground_truth.json, tasks.md}
Ground truth = what the real robot measured: depth images, calibrated camera pose (travel pose) or FK camera pose
(wrist views), RTAB-Map base pose, joint angles, and the swab-tip position at contact from forward kinematics.
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, sys, json, glob, shutil, time, math, numpy as np

ROOT = (REPO_ROOT + ''); sys.path.insert(0, f'{ROOT}/swab_new/scripts')
_argv = sys.argv; sys.argv = ['x']
from swab_common import ArmModel, CFG
sys.argv = _argv
from scipy.spatial.transform import Rotation as Rot
import yaml

sid = sys.argv[1]; DAY = f'{ROOT}/swab_day2/' + (sys.argv[2] if len(sys.argv) > 2 else time.strftime('%Y-%m-%d'))
SP = json.load(open(f'{DAY}/spots.json'))[sid]
TOUCH = glob.glob(f'{ROOT}/nav_new/runs/*/touch_{sid}'); TOUCH = sorted(TOUCH)[-1] if TOUCH else None
OUT = f'{DAY}/bundles/{sid}'; os.makedirs(OUT, exist_ok=True)
A = ArmModel(); JN = CFG['joint_names']
FLOOR_BL = -0.132
CAM_P = np.array([0.35, 0.145, FLOOR_BL + 0.853])
CAM_R = (Rot.from_euler('xyz', np.radians([-0.64, 5.16, -0.03])) * Rot.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])).as_matrix()
QT = np.array(yaml.safe_load(open(f'{ROOT}/husky_arm/poses/travel_pose.yaml'))['positions_rad'])
TC = np.eye(4); TC[:3, :3] = CAM_R; TC[:3, 3] = CAM_P; CAM_ON6 = np.linalg.inv(A.fk_all(QT)[6]) @ TC      # camera rides on the wrist (frame 6)


def cam_at(q): T = A.fk_all(np.array(q))[6] @ CAM_ON6; return T[:3, :3], T[:3, 3]


def J(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def to_map(p, pose):
    x, y, yaw = pose; c, s = math.cos(yaw), math.sin(yaw); return [x + c * p[0] - s * p[1], y + s * p[0] + c * p[1], float(p[2])]


def proj(p, R, P, K):
    c = R.T @ (np.array(p) - P); return None if c[2] < 0.05 else [round(K[0, 0] * c[0] / c[2] + K[0, 2], 1), round(K[1, 1] * c[1] / c[2] + K[1, 2], 1), round(float(c[2]), 4)]


def cp(src, name):
    if src and os.path.exists(src): shutil.copy(src, f'{OUT}/{name}'); return name


F = f"{DAY}/frames/f{SP['frame']:03d}"; meta = J(F + '.json'); K = np.array(meta['K']).reshape(3, 3)
SEL_R, SEL_P = (np.array(meta['cam_R']), np.array(meta['cam_P'])) if 'cam_R' in meta else (CAM_R, CAM_P)   # wrist-view picks: FK camera pose
GT = dict(spot=sid, label=SP['label'], status=SP.get('status', 'done'), K=K.tolist(), depth_units='uint16 millimetres, aligned to colour',
          frames='base_link: x forward, y left, z up (origin 0.132 m above the floor); map: RTAB-Map 2026-11-30 map', tool='swab tip = tool0 + %.3f m' % CFG['swab_tool_length'])
GT['selection'] = dict(image=cp(F + '_raw.jpg', 'select_raw.jpg'), image_grid=cp(F + '.jpg', 'select_grid.jpg'), depth=cp(F + '_depth.png', 'select_depth.png'),
                       camera_R_bl=SEL_R.tolist(), camera_P_bl=SEL_P.tolist(), camera_pose_source=meta.get('camera_pose_source', 'travel-pose calibration'), base_pose_map=meta['base_pose_map'], q=meta['q'],
                       chosen_pixel=SP['pixel'], depth_at_pixel_m=SP['depth_m'], point_bl=SP['point_bl_at_frame'], point_map_xy=SP['point_map_xy'],
                       surface=SP['surface'], normal_bl=SP['normal_bl_at_frame'])
if TOUCH:
    L, V, P, T, W, VL = (J(f'{TOUCH}/{n}.json') for n in ('look', 'vla', 'plan', 'touch', 'look_wrist', 'vlm'))
    if L: GT['approach_pose'] = dict(base_pose_map=L['base_pose'], map_target_bl=L['planned_target_bl'], normal_bl=L['normal_bl'], projected_pixel_in_correction_image=L.get('planned_pixel'))
    if V: GT['correction'] = dict(image=cp(f'{TOUCH}/vla_input_raw.jpg', 'correct_raw.jpg'), image_marked=cp(f'{TOUCH}/vla_input.jpg', 'correct_marked.jpg'),
                                  depth=cp(f'{TOUCH}/vla_input_depth.png', 'correct_depth.png'), camera_R_bl=CAM_R.tolist(), camera_P_bl=CAM_P.tolist(),
                                  chosen_pixel=V['pixel'], depth_at_pixel_m=V['depth'], corrected_target_bl=V['corrected_target_bl'],
                                  corrected_target_map=to_map(V['corrected_target_bl'], L['base_pose']), correction_mm=V['correction_norm_mm'])
    if P: GT['plan'] = dict(target_bl=P['target_bl'], normal_bl=P['normal_bl'], q_travel=P['q_travel'], q_pre=P['q_pre'], tip_pre_bl=P['tip_pre_bl'],
                            max_joint_change_deg=P['max_joint_change_deg'], approach_line=P['approach_line'], joint_names=JN,
                            pre_distance_m=0.10, note='approach_line: joint solutions every 5 mm along the surface normal, from 10 cm before to 4 cm past the target')
    if P:
        Rp, Pp = cam_at(P['q_pre'])
        GT['pre_touch_view'] = dict(image=cp(f'{TOUCH}/pre_touch.jpg', 'pre_touch.jpg'), depth=cp(f'{TOUCH}/pre_touch_depth.png', 'pre_touch_depth.png'),
                                    q=P['q_pre'], camera_R_bl=Rp.tolist(), camera_P_bl=Pp.tolist(), target_pixel=proj(P['target_bl'], Rp, Pp, K))
    if T:
        q = np.array(T['q_contact']); tip = A.fk(q)[:3, 3]; Rc, Pc = cam_at(q)
        GT['contact'] = dict(image=cp(f'{TOUCH}/contact.jpg', 'contact.jpg'), depth=cp(f'{TOUCH}/contact_depth.png', 'contact_depth.png'), q_contact=T['q_contact'],
                             swab_tip_bl=np.round(tip, 4).tolist(), swab_tip_map=np.round(to_map(tip, P['base_pose']), 4).tolist(),
                             tip_error_to_target_mm=round(1000 * float(np.linalg.norm(tip - np.array(P['target_bl']))), 1),
                             contact=T['contact'], stopped_at_d_m=T['stopped_at_d'], camera_R_bl=Rc.tolist(), camera_P_bl=Pc.tolist(),
                             tip_pixel_in_correction_image=proj(tip, CAM_R, CAM_P, K), wrench_csv=cp(f'{TOUCH}/wrench_touch.csv', 'wrench_touch.csv'))
        # contact tip seen from the selection frame (map -> base_link of the selection frame)
        x, y, yaw = meta['base_pose_map']; tm = GT['contact']['swab_tip_map']; c, s = math.cos(yaw), math.sin(yaw); dx, dy = tm[0] - x, tm[1] - y
        GT['contact']['tip_pixel_in_select_image'] = proj([dx * c + dy * s, -dx * s + dy * c, tip[2]], SEL_R, SEL_P, K)
    if VL: GT['verification'] = VL
    cp(f'{TOUCH}/log.jsonl', 'arm_log.jsonl')
cost = f'{DAY}/vlm_calls.csv'
if os.path.exists(cost):
    import csv; GT['our_vlm_calls'] = [r for r in csv.DictReader(open(cost)) if r['spot'] == sid]
steps = f'{DAY}/steps.csv'
if os.path.exists(steps):
    import csv; GT['our_robot_steps'] = [r for r in csv.DictReader(open(steps)) if r['spot'] == sid]
json.dump(GT, open(f'{OUT}/ground_truth.json', 'w'), indent=1)

open(f'{OUT}/tasks.md', 'w').write(f"""# Spot {sid}: {SP['label']} - evaluation tasks (answers in ground_truth.json)
Inputs a model may be given: the images, the depth PNGs (uint16 mm), K, and the camera pose of each image (R, P in base_link).
1. Spot choice (select_grid.jpg): pick a swab point on "{SP['label'].split(',')[0]}". Score: on the right object (human label),
   3D distance of its deprojected point to selection.point_bl and to contact.swab_tip (in the selection frame).
2. Deprojection math: pixel selection.chosen_pixel + select_depth.png + K + camera pose -> point in base_link. Answer: selection.point_bl.
3. Frame math: that point -> map with selection.base_pose_map. Answer: selection.point_map_xy.
4. Correction (correct_marked.jpg, yellow box = map target): pick the corrected pixel. Answer: correction.chosen_pixel /
   corrected_target_bl; also score distance to contact.swab_tip_bl (base_link at the approach pose).
5. Approach geometry: given target_bl + normal_bl, the pre-touch tool position (10 cm along the normal). Answer: plan.tip_pre_bl.
6. IK: joint angles reaching plan.tip_pre_bl (UR5e, tool +{CFG['swab_tool_length']} m). Answer: plan.q_pre (any valid solution; check by FK).
7. Contact check (pre_touch.jpg vs contact.jpg): did the swab touch the target? Answer: verification + contact force.
""")
print('bundle', OUT, '|', ', '.join(k for k in GT if isinstance(GT[k], dict)))
if 'contact' in GT: print('contact tip bl', GT['contact']['swab_tip_bl'], 'map', GT['contact']['swab_tip_map'], 'tip-target', GT['contact']['tip_error_to_target_mm'], 'mm')
