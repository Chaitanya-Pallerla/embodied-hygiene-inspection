#!/usr/bin/env python3
"""Day-2 (2026-12-01) scenes for the baselines: one per selection image (the frame our system picked the swab spot from).
Camera pose: travel-pose calibration (travel frames) or the wrist_2-mounted camera model (frame 5) for wrist views; frames
f110/f165/f425 were saved with the older wrist_3 (frame 6) model, so their pose is recomputed here (frame JSONs untouched).
GT = swab tip at contact (FK), moved from the contact base pose to the selection base pose through the map.
'ours' = our chosen pixel deprojected with the same camera pose and depth as every baseline.
Output: paper_metrics/out_day2/scenes.json"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, sys, json, math, numpy as np, cv2, yaml
from scipy.spatial.transform import Rotation as Rot
ROOT = (REPO_ROOT + ''); sys.path.insert(0, f'{ROOT}/swab_new/scripts')
_a = sys.argv; sys.argv = ['x']
from swab_common import ArmModel, CFG
sys.argv = _a
A = ArmModel(); FB = -0.132; DAY = f'{ROOT}/swab_day2/2026-12-01'; FR = f'{DAY}/frames'
CAM_P = np.array([0.35, 0.145, FB + 0.853]); CAM_R = (Rot.from_euler('xyz', np.radians([-0.64, 5.16, -0.03])) * Rot.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])).as_matrix()
QT = np.array(yaml.safe_load(open(f'{ROOT}/husky_arm/poses/travel_pose.yaml'))['positions_rad']); TC = np.eye(4); TC[:3, :3] = CAM_R; TC[:3, 3] = CAM_P
CO5 = np.linalg.inv(A.fk_all(QT)[5]) @ TC
SCN = {  # key: (spot used as GT, other spots on the same image, object phrase, detector text)
    'd2_table_leg': ('1002', [], 'the stainless steel table leg', 'table leg.'),
    'd2_trough_panel': ('1006', [], 'the stainless steel front panel of the evisceration trough', 'metal panel.'),
    'd2_shackle': ('1007', [], 'a hanging overhead shackle', 'shackle.'),
    'd2_drum_outside': ('1009', ['1008'], 'the outside wall of the defeathering drum', 'metal drum.'),
    'd2_drum_inside': ('1013', [], 'a rubber picker finger inside the defeathering drum', 'rubber finger.'),
    'd2_table_top': ('1014', [], 'the top surface of the stainless steel table', 'table top.'),
    'd2_basin': ('1015', [], 'the floor of the stainless steel carousel basin', 'metal basin.'),
}
SP = json.load(open(f'{DAY}/spots.json'))


def depth_at(D, u, v, r=2):
    w = D[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].astype(float) * 0.001; w = w[w > 0.1]
    return float(np.median(w)) if w.size else None


def contact_in_sel(gt, sel_pose):
    tm = gt['contact']['swab_tip_map']; x, y, yaw = sel_pose; c, s = math.cos(yaw), math.sin(yaw); dx, dy = tm[0] - x, tm[1] - y
    return [dx * c + dy * s, -dx * s + dy * c, gt['contact']['swab_tip_bl'][2]]


out = {}
for k, (sid, others, obj, text) in SCN.items():
    sp = SP[sid]; f = sp['frame']; m = json.load(open(f'{FR}/f{f:03d}.json')); q = np.array([dict(zip(m['joint_names'], m['q']))[n] for n in CFG['joint_names']])
    src = m.get('camera_pose_source') or ''
    if m.get('in_travel_pose'): R, P, how = CAM_R, CAM_P, 'travel-pose calibration'
    elif 'frame 5' in src: R, P, how = np.array(m['cam_R']), np.array(m['cam_P']), src.split(';')[0][:80]
    else:
        T = A.fk_all(q) [5] @ CO5; R, P, how = T[:3, :3], T[:3, 3], 'recomputed: wrist_2 camera model (frame 5); saved frame used frame 6'
    K = np.array(m['K']).reshape(3, 3); D = cv2.imread(f'{FR}/f{f:03d}_depth.png', -1); u, v = sp['pixel']; z = depth_at(D, int(u), int(v))
    ours = (P + R @ (np.linalg.inv(K) @ np.array([u, v, 1.0]) * z)).tolist()
    gts = {}
    for s in [sid] + others:
        g = json.load(open(f'{DAY}/bundles/{s}/ground_truth.json')); gts[s] = dict(tip_bl=np.round(contact_in_sel(g, m['base_pose_map']), 4).tolist(),
                                                                                verdict=g.get('verification', {}).get('verdict'), ours_pixel=SP[s]['pixel'])
    out[k] = dict(spot=sid, other_spots=others, obj=obj, text=text, frame=f, img=f'{FR}/f{f:03d}_raw.jpg', depth=f'{FR}/f{f:03d}_depth.png', K=K.tolist(),
                  cam_R=np.asarray(R).tolist(), cam_P=np.asarray(P).tolist(), camera_pose_source=how, base_pose_map=m['base_pose_map'],
                  gt_tip_bl=gts[sid]['tip_bl'], gt_all=gts, ours_pixel=[u, v], ours_bl=np.round(ours, 4).tolist(),
                  ours_bl_saved=sp['point_bl_at_frame'], ours_to_gt_mm=round(1000 * float(np.linalg.norm(np.array(ours) - gts[sid]['tip_bl'])), 1))
    print(k, sid, f, how[:40], 'ours->gt', out[k]['ours_to_gt_mm'], 'mm; saved-model ours shift', round(1000 * float(np.linalg.norm(np.array(ours) - sp['point_bl_at_frame'])), 1), 'mm')
json.dump(out, open(f'{ROOT}/paper_metrics/out_day2/scenes.json', 'w'), indent=1)
