#!/usr/bin/env python3
"""Stage 7: RViz simulation of the swab mission (ROS Noetic, rospy).

Publishes (all in frame 'map'):
  /swab/map               OccupancyGrid  (100 occupied, 0 traversable for the base, 50 seen-but-too-tight, -1 unknown)
  /swab/cloud_semantic    PointCloud2    segments coloured by VLM category
  /swab/cloud_rgb         PointCloud2    true colour
  /swab/candidates        MarkerArray    every candidate: green = reachable, red = not reachable (size = risk)
  /swab/plan              MarkerArray    chosen spots (10x10 cm patches), base poses, A* paths, labels, legend
  /swab/live              MarkerArray    swab-tip trail + status/justification text above the robot
  /swab/status            std_msgs/String
  /joint_states + TF map->base_link (simulated motion) for robot_state_publisher
Run via launch/swab_sim.launch. Nothing is sent to real hardware.
"""
import os, sys, json, math, textwrap, numpy as np, rospy, tf2_ros
from std_msgs.msg import String, Header, ColorRGBA
from sensor_msgs.msg import JointState, PointCloud2, PointField
from geometry_msgs.msg import TransformStamped, Point, Pose, Quaternion, Vector3
from nav_msgs.msg import OccupancyGrid, MapMetaData
from visualization_msgs.msg import Marker, MarkerArray
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swab_common import *

CAT_COL = {'floor': (0.55, 0.45, 0.42), 'floor_drain': (0.0, 0.45, 1.0), 'floor_wet_area': (0.3, 0.7, 1.0),
           'shackle_line': (1.0, 0.1, 0.1), 'shackle_carousel': (1.0, 0.35, 0.0), 'evisceration_trough': (1.0, 0.0, 0.8),
           'stainless_table': (0.9, 0.9, 0.0), 'cart': (0.6, 0.6, 0.2), 'product_bin': (1.0, 1.0, 1.0), 'tote': (0.2, 0.2, 1.0),
           'equipment_frame': (0.0, 0.85, 0.85), 'equipment_housing': (0.0, 0.6, 0.6), 'ice_machine': (0.6, 0.9, 1.0),
           'utensil': (1.0, 0.6, 0.8), 'handwash_sink': (0.5, 1.0, 0.5), 'cleaning_tool': (0.6, 0.3, 0.9), 'hose': (0.2, 0.8, 0.3),
           'door': (0.8, 0.2, 0.2), 'wall': (0.35, 0.35, 0.4), 'pipe': (0.5, 0.5, 0.55), 'electrical_box': (0.4, 0.4, 0.4),
           'fan_air_mover': (0.45, 0.2, 0.6), 'waste_container': (0.7, 0.1, 0.1), 'container_stack': (0.25, 0.25, 0.25),
           'step_platform': (1.0, 0.85, 0.2), 'ppe': (0.1, 0.6, 0.3), 'overhead_structure': (0.3, 0.3, 0.3),
           'merged_structure': (0.4, 0.42, 0.45), 'unknown': (0.3, 0.3, 0.3)}


def col(r, g, b, a=1.0): return ColorRGBA(r, g, b, a)


def quat_from_R(M):
    q = R.from_matrix(M).as_quat(); return Quaternion(*q)


def cloud_msg(P, C, frame='map'):
    rgb = (C[:, 0].astype(np.uint32) << 16) | (C[:, 1].astype(np.uint32) << 8) | C[:, 2].astype(np.uint32)
    arr = np.zeros(len(P), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<u4')])
    arr['x'], arr['y'], arr['z'], arr['rgb'] = P[:, 0], P[:, 1], P[:, 2], rgb
    m = PointCloud2(); m.header = Header(frame_id=frame, stamp=rospy.Time.now()); m.height = 1; m.width = len(P)
    m.fields = [PointField('x', 0, 7, 1), PointField('y', 4, 7, 1), PointField('z', 8, 7, 1), PointField('rgb', 12, 7, 1)]
    m.is_bigendian = False; m.point_step = 16; m.row_step = 16 * len(P); m.is_dense = True; m.data = arr.tobytes()
    return m


class Sim:
    def __init__(self):
        rospy.init_node('swab_sim')
        self.rate_hz = 30.0
        self.speed = rospy.get_param('~sim_speed', 1.0)          # >1 = faster than real time
        self.decision_file = rospy.get_param('~decision', 'vla_decision.json')
        self.A = ArmModel()
        self.labels = {l['id']: l for l in load_json(rospy.get_param('~labels', 'vlm_labels.json'))['labels']}
        self.plan = {c['cid']: c for c in load_json('swab_plan.json')['plan']}
        self.dec = load_json(self.decision_file)
        self.order = [cid for cid in self.dec.get('execution_order', self.dec['ranking']) if cid in self.plan]
        g = np.load(os.path.join(DATA, 'grid.npz')); self.g = g
        self.GH, self.gx0, self.gy0, self.gres = g['ground'], float(g['gx0']), float(g['gy0']), float(g['gres'])
        self.joint_names_all = self._movable_joints()
        self.q = np.array(CFG['home'], float)
        self.base = list(load_json('swab_plan.json')['start']) + [0.0]
        r0 = np.loadtxt(os.path.join(EXPORT, 'latest_poses.txt'), comments='#')[:3, 1:3]
        self.base[2] = math.atan2(r0[2, 1] - r0[0, 1], r0[2, 0] - r0[0, 0])
        self.trails = [[]]; self.status = 'initialising'; self.why = ''
        self.tfb = tf2_ros.TransformBroadcaster()
        L = dict(latch=True, queue_size=1)
        self.pub_js = rospy.Publisher('/joint_states', JointState, queue_size=5)
        self.pub_map = rospy.Publisher('/swab/map', OccupancyGrid, **L)
        self.pub_sem = rospy.Publisher('/swab/cloud_semantic', PointCloud2, **L)
        self.pub_rgb = rospy.Publisher('/swab/cloud_rgb', PointCloud2, **L)
        self.pub_cand = rospy.Publisher('/swab/candidates', MarkerArray, **L)
        self.pub_plan = rospy.Publisher('/swab/plan', MarkerArray, **L)
        self.pub_live = rospy.Publisher('/swab/live', MarkerArray, queue_size=2)
        self.pub_status = rospy.Publisher('/swab/status', String, queue_size=2, latch=True)

    def _movable_joints(self):
        from urdf_parser_py.urdf import URDF
        import io, contextlib
        with contextlib.redirect_stderr(io.StringIO()):
            u = URDF.from_xml_string(open(URDF_PATH).read())
        return [j.name for j in u.joints if j.type not in ('fixed',)]

    def ground_z(self, x, y):
        i = int(np.clip((x - self.gx0) / self.gres, 0, self.GH.shape[1] - 1)); j = int(np.clip((y - self.gy0) / self.gres, 0, self.GH.shape[0] - 1))
        return float(self.GH[j, i])

    # ------------------------------------------------------------------ static content
    def publish_static(self):
        g = self.g; res = float(g['res'])
        grid = np.full(g['free'].shape, -1, np.int8); grid[g['free']] = 50; grid[g['traversable']] = 0; grid[g['occupied']] = 100
        m = OccupancyGrid(); m.header = Header(frame_id='map', stamp=rospy.Time.now())
        m.info = MapMetaData(resolution=res, width=grid.shape[1], height=grid.shape[0])
        m.info.origin = Pose(Point(float(g['x0']), float(g['y0']), float(g['floor_z']) - 0.02), Quaternion(0, 0, 0, 1))
        m.data = grid.ravel().tolist(); self.pub_map.publish(m)
        P, Crgb = read_ply_xyzrgb(os.path.join(DATA, 'proc_cloud.ply')); seg = np.load(os.path.join(DATA, 'seg_ids.npy'))
        keep = np.arange(0, len(P), 2)
        P, Crgb, seg = P[keep], Crgb[keep], seg[keep]
        Csem = np.full((len(P), 3), 70, np.uint8)
        for sid, l in self.labels.items():
            Csem[seg == sid] = (np.array(CAT_COL.get(l['category'], (0.3, 0.3, 0.3))) * 255).astype(np.uint8)
        self.pub_sem.publish(cloud_msg(P, Csem)); self.pub_rgb.publish(cloud_msg(P, Crgb))
        # candidates
        ma = MarkerArray(); cands = load_json('candidates.json')['candidates']
        for reach, ns, c_ in ((True, 'reachable', col(0.1, 0.95, 0.2, 0.9)), (False, 'unreachable', col(0.95, 0.1, 0.1, 0.7))):
            mk = Marker(); mk.header.frame_id = 'map'; mk.ns = ns; mk.id = 0; mk.type = Marker.SPHERE_LIST
            mk.scale = Vector3(0.07, 0.07, 0.07); mk.pose.orientation.w = 1; mk.color = c_
            for c in cands:
                if c['reachable'] == reach: mk.points.append(Point(*c['point'])); mk.colors.append(col(c_.r, c_.g, c_.b, 0.35 + 0.65 * c['risk_prior']))
            ma.markers.append(mk)
        # labels for high-risk unreachable sites (the shackle line) so the gap is visible
        ranked = load_json('ranked_candidates.json')
        seen = set()
        def short(r):
            r = r or ''
            if r.startswith('no drivable'): return 'too high/far for any drivable base pose'
            if 'collide' in r: return 'arm would collide with nearby structure'
            return r[:45]
        for i, c in enumerate(ranked['high_risk_unreachable']):
            if c['category'] in seen: continue
            seen.add(c['category']); cc = next(x for x in cands if x['cid'] == c['cid'])
            t = Marker(); t.header.frame_id = 'map'; t.ns = 'unreachable_text'; t.id = i; t.type = Marker.TEXT_VIEW_FACING
            t.pose.position = Point(cc['point'][0], cc['point'][1], cc['point'][2] + 0.25); t.pose.orientation.w = 1
            t.scale.z = 0.10; t.color = col(1, 0.45, 0.45)
            t.text = f"NOT REACHABLE: {c['label']} (risk {c['risk_prior']:.2f}, {c['height_above_floor']:.1f} m)\n{short(c.get('fail_reason'))}"
            ma.markers.append(t)
        self.pub_cand.publish(ma)
        # plan
        ma = MarkerArray(); k = 0
        for i, cid in enumerate(self.order):
            c = self.plan[cid]; p = np.array(c['point']); n = np.array(c['normal'])
            Tg = tool_goal_from_surface(p, n)
            patch = Marker(); patch.header.frame_id = 'map'; patch.ns = 'patch'; patch.id = i; patch.type = Marker.CUBE
            patch.pose = Pose(Point(*(p + n * 0.005)), quat_from_R(Tg[:3, :3])); patch.scale = Vector3(0.10, 0.10, 0.01)
            patch.color = col(1, 0.9, 0, 0.9); ma.markers.append(patch)
            arr = Marker(); arr.header.frame_id = 'map'; arr.ns = 'normal'; arr.id = i; arr.type = Marker.ARROW
            arr.points = [Point(*(p + n * 0.35)), Point(*(p + n * 0.02))]; arr.scale = Vector3(0.02, 0.04, 0.06); arr.color = col(1, 0.9, 0)
            ma.markers.append(arr)
            t = Marker(); t.header.frame_id = 'map'; t.ns = 'spot_label'; t.id = i; t.type = Marker.TEXT_VIEW_FACING
            t.pose.position = Point(p[0], p[1], p[2] + 0.45); t.pose.orientation.w = 1; t.scale.z = 0.13; t.color = col(1, 1, 0.3)
            t.text = f"#{i + 1} {c['label']}\nZone {c['hygiene_zone']} | risk {c['risk']:.2f} | reach {c['feasibility']:.2f}"
            ma.markers.append(t)
            b = Marker(); b.header.frame_id = 'map'; b.ns = 'base_pose'; b.id = i; b.type = Marker.ARROW
            bx, by, yaw, bz = c['base']; b.pose = Pose(Point(bx, by, bz - 0.15), quat_from_R(R.from_euler('z', yaw).as_matrix()))
            b.scale = Vector3(0.5, 0.08, 0.08); b.color = col(0.2, 0.6, 1, 0.8); ma.markers.append(b)
        # legend
        for j, (cat, cc) in enumerate(sorted(CAT_COL.items())):
            t = Marker(); t.header.frame_id = 'map'; t.ns = 'legend'; t.id = j; t.type = Marker.TEXT_VIEW_FACING
            t.pose.position = Point(float(g['x0']) - 0.5, float(g['y0']) + 2 + j * 0.28, 1.0); t.pose.orientation.w = 1
            t.scale.z = 0.2; t.color = col(*cc); t.text = cat; ma.markers.append(t)
        self.pub_plan.publish(ma)

    # ------------------------------------------------------------------ live state
    def publish_state(self):
        now = rospy.Time.now()
        x, y, yaw = self.base
        t = TransformStamped(); t.header.stamp = now; t.header.frame_id = 'map'; t.child_frame_id = 'base_link'
        t.transform.translation = Vector3(x, y, self.ground_z(x, y) + 0.163)
        t.transform.rotation = quat_from_R(R.from_euler('z', yaw).as_matrix()); self.tfb.sendTransform(t)
        js = JointState(); js.header.stamp = now; js.name = self.joint_names_all
        qmap = dict(zip(CFG['joint_names'], self.q)); js.position = [float(qmap.get(n, 0.0)) for n in js.name]
        self.pub_js.publish(js)
        ma = MarkerArray()
        for k, tr in enumerate(self.trails):
            if len(tr) < 2: continue
            m = Marker(); m.header.frame_id = 'map'; m.ns = 'swab_trail'; m.id = k; m.type = Marker.LINE_STRIP
            m.scale.x = 0.008; m.color = col(1, 0, 1); m.pose.orientation.w = 1; m.points = [Point(*p) for p in tr]
            ma.markers.append(m)
        h = Marker(); h.header.frame_id = 'map'; h.ns = 'status'; h.id = 0; h.type = Marker.TEXT_VIEW_FACING
        h.pose.position = Point(x, y, 2.1); h.pose.orientation.w = 1; h.scale.z = 0.12; h.color = col(1, 1, 1)
        h.text = self.status + ('\n' + '\n'.join(textwrap.wrap(self.why, 70)) if self.why else '')
        ma.markers.append(h); self.pub_live.publish(ma)

    def tip_world(self):
        x, y, yaw = self.base
        Tb = pose_from_xy_yaw(x, y, yaw, self.ground_z(x, y) + 0.163)
        return (Tb @ self.A.fk(self.q))[:3, 3]

    def step(self, dt):
        rospy.sleep(dt / self.speed); self.publish_state()
        if rospy.is_shutdown(): raise rospy.ROSInterruptException('shutdown')

    # ------------------------------------------------------------------ motions
    def move_joints(self, q_goal, vmax=0.8, record=False):
        q0 = self.q.copy(); q_goal = np.array(q_goal)
        d = (q_goal - q0 + np.pi) % (2 * np.pi) - np.pi
        T = max(np.max(np.abs(d)) / vmax, 0.3); n = int(T * self.rate_hz)
        for i in range(1, n + 1):
            s = i / n; s = 3 * s * s - 2 * s ** 3
            self.q = q0 + d * s
            if record: self.trails[-1].append(self.tip_world())
            self.step(1.0 / self.rate_hz)

    def drive(self, path, yaw_goal, v=0.5, w=0.8):
        pts = [np.array(p) for p in path]
        for p in pts[1:]:
            while True:
                x, y, yaw = self.base; d = p - np.array([x, y]); dist = np.linalg.norm(d)
                if dist < 0.03: break
                th = math.atan2(d[1], d[0]); e = (th - yaw + np.pi) % (2 * np.pi) - np.pi
                yaw += np.clip(e, -w / self.rate_hz, w / self.rate_hz)
                if abs(e) < 0.6: x += min(v / self.rate_hz, dist) * math.cos(th); y += min(v / self.rate_hz, dist) * math.sin(th)
                self.base = [x, y, yaw]; self.step(1.0 / self.rate_hz)
        while True:
            e = (yaw_goal - self.base[2] + np.pi) % (2 * np.pi) - np.pi
            if abs(e) < 0.01: break
            self.base[2] += np.clip(e, -w / self.rate_hz, w / self.rate_hz); self.step(1.0 / self.rate_hz)

    def ik_local(self, p, n, seed):
        x, y, yaw = self.base
        Tb = pose_from_xy_yaw(x, y, yaw, self.ground_z(x, y) + 0.163)
        r = self.A.ik(np.linalg.inv(Tb) @ tool_goal_from_surface(p, n), [seed, CFG['home']], iters=80)
        return None if r is None else r[0]

    def swab(self, c):
        p = np.array(c['point']); n = np.array(c['normal'])
        # re-solve IK from the base pose actually reached (as the real robot must do after localisation)
        qc = self.ik_local(p, n, np.array(c['q']))
        if qc is None: qc = np.array(c['q'])
        q_pre = self.ik_local(p + n * 0.10, n, qc)
        if q_pre is None: q_pre = qc
        self.status = 'pre-approach: swab 10 cm off the surface'; self.move_joints(q_pre)
        self.status = 'approach along surface normal'; self.move_joints(qc, vmax=0.25, record=True)
        self.contact_err = float(np.linalg.norm(self.tip_world() - p))
        u = np.cross(n, [0, 0, 1.0]); u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-3 else np.array([1.0, 0, 0]); v = np.cross(n, u)
        seed = qc; self.status = 'swabbing 10 x 10 cm raster (5 passes)'
        for k, sv in enumerate(np.linspace(-0.05, 0.05, 5)):
            for su in ((-0.05, 0.05) if k % 2 == 0 else (0.05, -0.05)):
                q = self.ik_local(p + su * u + sv * v, n, seed)
                if q is not None: self.move_joints(q, vmax=0.3, record=True); seed = q
        self.status = 'retract'; self.move_joints(q_pre, vmax=0.4, record=True)
        self.trails.append([])

    def run(self):
        self.publish_static(); rospy.sleep(0.5); self.publish_static()
        self.status = 'mission start: ' + ' -> '.join(f"#{i + 1}" for i in range(len(self.order)))
        for _ in range(int(2 * self.rate_hz)): self.step(1.0 / self.rate_hz)
        notes = self.dec.get('per_spot_notes', {})
        log = []
        from s6_decision_engine_paths import astar_path
        for i, cid in enumerate(self.order):
            c = self.plan[cid]
            self.why = notes.get(str(cid), '') + ' ' + c['justification']
            self.status = f"[{i + 1}/{len(self.order)}] stow arm"; self.pub_status.publish(self.status)
            self.move_joints(CFG['home'])
            path = astar_path(self.base[:2], c['base'][:2]) or [self.base[:2], c['base'][:2]]
            self.status = f"[{i + 1}/{len(self.order)}] driving to base pose for: {c['label']}"; self.pub_status.publish(self.status)
            self.drive(path, c['base'][2])
            self.status = f"[{i + 1}/{len(self.order)}] at {c['label']}"; self.swab(c)
            log.append({'cid': cid, 'label': c['label'], 'zone': int(self.dec.get('zone_override', {}).get(str(cid), c['hygiene_zone'])), 'time': rospy.get_time(),
                                                'base': self.base, 'q_contact': c['q'], 'tip_error_at_contact_m': round(self.contact_err, 4)})
            self.status = f"[{i + 1}/{len(self.order)}] sample logged"; self.pub_status.publish(self.status)
        self.move_joints(CFG['home']); self.why = ''
        self.status = 'mission complete: %d swabs (see output/sim_log.json)' % len(log); self.pub_status.publish(self.status)
        save_json({'order': self.order, 'samples': log}, 'sim_log.json', where=OUT)
        while not rospy.is_shutdown(): self.step(1.0 / self.rate_hz)


if __name__ == '__main__':
    try: Sim().run()
    except rospy.ROSInterruptException: pass
