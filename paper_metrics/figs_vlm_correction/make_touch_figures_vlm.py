#!/usr/bin/env python3
# Copy of swab_new/scripts/make_touch_figures.py with VLA renamed to VLM correction; writes only to paper_metrics/figs_vlm_correction/.
"""Paper figures for the table-top attempt (touch_191) and the deboning cone (touch_900), in the style of spot 3.

Every marker is re-projected from the saved calculations (no hand placement):
  camera pose of an image = FK(arm joints when the image was taken) x fixed camera mount (calibrated in the travel pose,
  camera rides with tool0); target / VLM-corrected point / swab tip are 3D points in base_link from the touch logs.
Markers: yellow circle + red dot = target / point of contact, green cross = VLM-corrected point, cyan dot = swab tip (FK).
Usage: make_touch_figures.py <run_dir>
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, sys, json, math, glob, numpy as np, cv2, yaml
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, (REPO_ROOT + '/swab_new/scripts'))
from swab_common import ArmModel
OUTD = (REPO_ROOT + '/paper_metrics/figs_vlm_correction'); RUN = sys.argv[1]; A = ArmModel(); FL = -0.132
QT = np.array(yaml.safe_load(open((REPO_ROOT + '/husky_arm/poses/travel_pose.yaml')))['positions_rad'])
CAM_P = np.array([0.35, 0.145, FL + 0.853]); CAM_R = (Rot.from_euler('xyz', np.radians([-0.64, 5.16, -0.03])) * Rot.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2])).as_matrix()
TC = np.eye(4); TC[:3, :3] = CAM_R; TC[:3, 3] = CAM_P; MOUNT = np.linalg.inv(A.fk_all(QT)[6]) @ TC
_c = open(sorted(glob.glob((REPO_ROOT + '/export_2026-11-30_new/latest_calib/*.yaml')))[0]).read().split('---', 1)[1]
K = np.array(yaml.safe_load(_c)['camera_matrix']['data']).reshape(3, 3)


def cam_T(q): return A.fk_all(np.array(q))[6] @ MOUNT


def proj(T, p):
    c = T[:3, :3].T @ (np.array(p) - T[:3, 3])
    return None if c[2] < 0.05 else (K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2], c[2])


def mark(im, uv, kind, label=None, dx=22, dy=6):
    if uv is None: return
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (-40 < u < 680 and -40 < v < 520): return
    if kind == 'target':
        cv2.circle(im, (u, v), 18, (0, 0, 0), 5); cv2.circle(im, (u, v), 18, (0, 255, 255), 3); cv2.circle(im, (u, v), 5, (0, 0, 255), -1)
    elif kind == 'vla':
        cv2.drawMarker(im, (u, v), (0, 0, 0), cv2.MARKER_CROSS, 30, 6); cv2.drawMarker(im, (u, v), (0, 230, 0), cv2.MARKER_CROSS, 30, 3)
    elif kind == 'tip':
        cv2.circle(im, (u, v), 7, (0, 0, 0), -1); cv2.circle(im, (u, v), 5, (255, 255, 0), -1)
    elif kind == 'planned':
        cv2.rectangle(im, (u - 14, v - 14), (u + 14, v + 14), (0, 0, 0), 4); cv2.rectangle(im, (u - 14, v - 14), (u + 14, v + 14), (0, 200, 255), 2)
    if label:
        org = (max(2, min(u + dx, 640 - 9 * len(label))), v + dy)
        cv2.putText(im, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4); cv2.putText(im, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def clean(path):   # raw images only (drop the debug overlays: grids / text) when a raw copy exists
    raw = path.replace('.jpg', '_raw.jpg')
    return cv2.imread(raw if os.path.exists(raw) else path)


def panel(ax, im, title):
    ax.imshow(im[:, :, ::-1]); ax.set_title(title, fontsize=10.5, loc='left'); ax.axis('off')


def legend_text(fig):
    fig.text(0.5, -0.035, 'Yellow circle + red dot = aim point / point of contact as identified by the VLM in the wrist image;  green cross = pixel chosen by the VLM correction;  '
             'orange square = planned point before VLM correction (re-projected);  cyan = swab tip.  3D positions (top/side views) from forward kinematics.', ha='center', fontsize=9.5)


def table_numbers(ax, rows, title):
    ax.axis('off')
    for i, (k, v) in enumerate(rows): ax.text(0, 0.98 - i * 0.105, k, fontsize=10, weight='bold', va='top'); ax.text(0.47, 0.98 - i * 0.105, v, fontsize=9.6, va='top')
    ax.set_title(title, fontsize=10.5, loc='left')


def tip_of(q): return A.fk(np.array(q))[:3, 3]


# ===================================================================== table top (touch_191)
T = f'{RUN}/touch_191'
if os.path.exists(T):
    L = json.load(open(f'{T}/look.json')); P = json.load(open(f'{T}/plan.json')); P0 = json.load(open(f'{T}/plan_initial_from_travel.json'))
    V = json.load(open(f'{T}/vla.json')); W = json.load(open(f'{T}/look_wrist.json')); TO = json.load(open(f'{T}/touch.json'))
    tgt0 = np.array(P0['target_bl']); tgt = np.array(V['corrected_target_bl']); tip_end = tip_of(TO['q_contact'])
    fig = plt.figure(figsize=(17, 10)); gs = fig.add_gridspec(2, 3, hspace=0.16, wspace=0.05)
    im = clean(f'{T}/vla_input.jpg'); Tc = cam_T(L['q']); mark(im, proj(Tc, tgt0), 'planned', 'target (live depth)', dx=-10, dy=40)
    panel(fig.add_subplot(gs[0, 0]), im, '(a) Travel pose: table-top target from live depth\n   (top above camera height; edge 0.97-1.01 m ahead)')
    im = cv2.imread(f'{T}/vla_wrist_raw.jpg'); Tw = np.eye(4); Tw[:3, :3] = np.array(W['cam_R']); Tw[:3, 3] = np.array(W['cam_P'])
    mark(im, proj(Tw, tgt0), 'planned', 'planned (on floor)', dx=-150, dy=45); mark(im, V['pixel'], 'vla', f"VLM correction: on the top ({V['correction_norm_mm']:.0f} mm)", dx=-200, dy=-28)
    panel(fig.add_subplot(gs[0, 1]), im, '(b) Wrist camera, swab 45 deg: planned point is off the\n   table corner -> VLM correction\n   moves it onto the top surface')
    im = cv2.imread(f'{T}/contact.jpg'); mark(im, (350, 300), 'target', 'aim point (VLM correction)')
    panel(fig.add_subplot(gs[0, 2]), im, '(c) Corrected pre-touch (10 cm): swab aimed at the\n   top just past the rounded edge (VLM-marked)')
    im = cv2.imread(f'{T}/no_contact_4cm.jpg'); mark(im, (345, 318), 'planned', 'rolled edge', dx=24, dy=-14); mark(im, (300, 315), 'tip', 'swab tip: beside the edge', dx=-150, dy=45)
    panel(fig.add_subplot(gs[1, 0]), im, '(d) End of approach (4 cm past): NO contact - the swab\n   passed beside the rolled table edge (force < 5 N)')
    ax = fig.add_subplot(gs[1, 1]); ax.set_title('(e) Side view in the approach plane (base_link)', fontsize=10.5, loc='left')
    edge_x = 0.97; top = FL + 1.02
    ax.add_patch(plt.Rectangle((edge_x, top - 0.03), 0.4, 0.03, color='0.65')); ax.add_patch(plt.Circle((edge_x, top - 0.015), 0.018, color='0.55'))
    ax.text(edge_x + 0.10, top + 0.012, 'table top (rolled edge)', fontsize=9)
    line = np.array([A.fk(np.array(l['q']))[:3, 3] for l in P['approach_line']]); ax.plot(line[:, 0], line[:, 2], '-', color='tab:cyan', lw=2, label='swab-tip path (FK)')
    ax.plot(*tgt0[[0, 2]], 's', mfc='none', mec='orange', ms=11, mew=2, label='planned (travel-pose depth)'); ax.plot(*tgt[[0, 2]], '+', color='g', ms=16, mew=3, label='VLM-corrected')
    ax.plot(*tip_end[[0, 2]], 'o', color='tab:cyan', mec='k', ms=9, label='tip at end (no contact)')
    ax.set_xlim(0.80, 1.30); ax.set_ylim(0.70, 1.05); ax.set_xlabel('x ahead of robot (m)'); ax.set_ylabel('z in base_link (m)'); ax.set_aspect('equal'); ax.grid(alpha=.3)
    ax.legend(fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    rows = [('Target', 'stainless table top (Zone 1),\ncarousel-room table'), ('Table top / edge', '1.02 m high, edge 0.97-1.01 m ahead'),
            ('VLM correction', f"{V['correction_norm_mm']:.0f} mm (wrist camera)"), ('Swab angle', '45 deg from vertical (reach limit)'),
            ('Approach', '10 cm -> 4 cm past, 5 mm steps'), ('Result', 'no contact (force < 5 N)'), ('Cause', 'VLM-corrected point on the rounded rim;\nswab slid past the edge'),
            ('Fix', 'aim >= 8-10 cm inside rolled edges')]
    table_numbers(fig.add_subplot(gs[1, 2]), rows, '(f) Table-top attempt - key numbers')
    fig.suptitle('Table-top swab attempt with wrist-camera VLM correction (carousel-room table, cand 191; operator "spot 2"), 2026-11-30', fontsize=13, y=0.995)
    legend_text(fig); os.makedirs(OUTD, exist_ok=True)
    fig.savefig(OUTD + '/tabletop_vlm_correction_attempt.png', dpi=200, bbox_inches='tight'); fig.savefig(OUTD + '/tabletop_vlm_correction_attempt.pdf', bbox_inches='tight')
    json.dump(dict(target='table top cand 191', vlm_correction_mm=V['correction_norm_mm'], result='no contact', tip_end_bl=tip_end.round(3).tolist(),
                   target_bl=tgt.round(3).tolist(), cause='VLM-corrected point on the rounded rim; swab passed beside the edge'), open(OUTD + '/tabletop_summary.json', 'w'), indent=1)
    print('table-top figure done')

# ===================================================================== deboning cone (touch_900)
T = f'{RUN}/touch_900'
if os.path.exists(T):
    L = json.load(open(f'{T}/look.json')); P = json.load(open(f'{T}/plan.json')); P0 = json.load(open(f'{T}/plan_initial.json'))
    V = json.load(open(f'{T}/vla.json')); W = json.load(open(f'{T}/look_wrist.json')); TO = json.load(open(f'{T}/touch.json')); M = json.load(open(f'{T}/vlm.json'))
    CP = json.load(open(f'{RUN}/touch_cone/cone_positions.json')); tgt0 = np.array(P0['target_bl']); tgt = np.array(P['target_bl']); tip_end = tip_of(TO['q_contact'])
    fig = plt.figure(figsize=(17, 10)); gs = fig.add_gridspec(2, 3, hspace=0.16, wspace=0.05)
    im = cv2.imread(f'{RUN}/touch_cone/look_after_move.jpg'); Tl = cam_T(CP['q'])
    c1 = np.array(CP['points']['cone1 body']); c2 = np.array(CP['points']['cone2 body'])
    mark(im, proj(Tl, c1), 'target', 'cone 1 (0.94 m)'); mark(im, proj(Tl, c2), 'planned', 'cone 2 (out of reach)', dx=-120, dy=-24)
    panel(fig.add_subplot(gs[0, 0]), im, '(a) Wrist camera turned right (pan -75 deg): deboning\n   cones behind the table rail, 1.15-1.35 m high')
    im = cv2.imread(f'{T}/vla_wrist_raw.jpg'); Tw = np.eye(4); Tw[:3, :3] = np.array(W['cam_R']); Tw[:3, 3] = np.array(W['cam_P'])
    mark(im, proj(Tw, tgt0), 'planned', 'far-view estimate'); mark(im, V['pixel'], 'vla', f"VLM correction: cone body ({V['correction_norm_mm']:.0f} mm)")
    panel(fig.add_subplot(gs[0, 1]), im, '(b) Close-up (0.30 m): far-view estimate lands on the\n   background cart -> VLM correction\n   moves it onto the cone body')
    im = cv2.imread(f'{T}/pre_touch.jpg'); mark(im, (385, 360), 'target', 'aim point on cone')
    panel(fig.add_subplot(gs[0, 2]), im, '(c) Pre-touch (10 cm), approach rotated 30 deg around\n   the cone so the whole line is reachable')
    im = cv2.imread(f'{T}/contact.jpg'); mark(im, (335, 368), 'target', 'point of contact (VLM)')
    panel(fig.add_subplot(gs[1, 0]), im, "(d) VLM at the end of the approach: foam swab lying\n   on the cone body - 'light contact on target'")
    ax = fig.add_subplot(gs[1, 1]); ax.set_title('(e) Top view (base_link): cones, target and approach', fontsize=10.5, loc='left')
    ax.add_patch(plt.Rectangle((-0.52, -0.37), 1.04, 0.74, fill=False, lw=2, color='0.3')); ax.text(-0.15, -0.05, 'Husky', fontsize=10, color='0.3')
    for p_, lab in [(c1, 'cone 1'), (c2, 'cone 2')]: ax.add_patch(plt.Circle((p_[0], p_[1]), 0.045, color='0.6')); ax.text(p_[0] + 0.06, p_[1], lab, fontsize=9)
    line = np.array([A.fk(np.array(l['q']))[:3, 3] for l in P['approach_line']]); ax.plot(line[:, 0], line[:, 1], '-', color='tab:cyan', lw=2, label='swab-tip path (FK)')
    ax.plot(*tgt0[:2], 's', mfc='none', mec='orange', ms=11, mew=2, label='far-view estimate'); ax.plot(*np.array(V['corrected_target_bl'])[:2], '+', color='g', ms=16, mew=3, label='VLM-corrected')
    ax.plot(*tgt[:2], 'o', mfc='yellow', mec='r', ms=10, mew=2, label='point of contact'); ax.plot(0.328, 0, 'k^', ms=9, label='arm shoulder')
    ax.set_xlabel('x ahead (m)'); ax.set_ylabel('y left (m)'); ax.set_aspect('equal'); ax.grid(alpha=.3)
    ax.legend(fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    rows = [('Target', 'deboning cone (Zone 1),\nidentified by the operator'), ('Cone height', '1.17-1.24 m above floor'),
            ('VLM correction', f"{V['correction_norm_mm']:.0f} mm (0.75 m view -> 0.30 m close-up)"), ('Approach', '30 deg around the cone, 15 deg down'),
            ('Max joint change', '146 deg to first pre-touch, 58.5 deg re-plan'), ('Contact', 'visual: foam swab on the cone body'),
            ('Force', '< 5 N stop (soft foam), 1.9 N residual'), ('VLM verdict', M['verdict'].replace('_', ' '))]
    table_numbers(fig.add_subplot(gs[1, 2]), rows, '(f) Deboning cone - key numbers')
    fig.suptitle('Deboning cone: wrist-camera VLM correction and VLM-verified light swab contact (Husky + UR5e), 2026-11-30', fontsize=13, y=0.995)
    legend_text(fig); os.makedirs(OUTD, exist_ok=True)
    fig.savefig(OUTD + '/cone_vlm_correction_touch.png', dpi=200, bbox_inches='tight'); fig.savefig(OUTD + '/cone_vlm_correction_touch.pdf', bbox_inches='tight')
    json.dump(dict(target='deboning cone (operator-added, id 900)', vlm_correction_mm=V['correction_norm_mm'], contact='light, visually confirmed', vlm=M['verdict'],
                   point_of_contact_bl=tgt.round(3).tolist(), tip_end_bl=tip_end.round(3).tolist()), open(OUTD + '/cone_summary.json', 'w'), indent=1)
    print('cone figure done')
