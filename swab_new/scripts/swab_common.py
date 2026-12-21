"""Shared paths, robot kinematics (read from the UAR07 Husky + UR5e URDF) and helpers.

Copy of swab_sim for the 2026-11-30 map. Nothing here writes outside swab_new/. Inputs are read-only references to the earlier export.
"""
import os, json
import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORT = os.path.join(os.path.dirname(ROOT), 'export_2026-11-30_new')   # read-only inputs (new map, 2026-11-30)
DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(ROOT, 'output')
URDF_PATH = os.path.join(ROOT, 'urdf', 'uar07_husky_generated.urdf')
os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)

CFG = {
    'grid_res': 0.05,             # m, occupancy grid
    'robot_inflation': 0.45,      # m, base centre clearance (Husky 0.99 x 0.67 m + margin)
    'swab_tool_length': 0.23,     # m, swab TIP beyond ur_arm_tool0 along +z (measured on the real tool, 2026-11-30)
    'standoff': 0.0,              # m, extra gap between swab tip and surface at contact
    'swab_patch': 0.10,           # m, 10 x 10 cm swab area (common EMP practice)
    'arm_reach': 0.85,            # m, UR5e nominal reach
    'joint_names': ['ur_arm_shoulder_pan_joint', 'ur_arm_shoulder_lift_joint', 'ur_arm_elbow_joint',
                    'ur_arm_wrist_1_joint', 'ur_arm_wrist_2_joint', 'ur_arm_wrist_3_joint'],
    'home': [0.8, -2.4, 2.5, -3.25, -1.6, 0.0],   # 'stow'-like pose taken from husky.srdf
}


def save_json(obj, name, where=DATA):
    p = os.path.join(where, name)
    with open(p, 'w') as f: json.dump(obj, f, indent=1)
    return p


def load_json(name, where=DATA):
    with open(os.path.join(where, name)) as f: return json.load(f)


def write_ply(path, P, C):
    hdr = (f'ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\n'
           f'property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    rec = np.zeros(len(P), dtype=[('p', '<f4', 3), ('c', 'u1', 3)]); rec['p'] = P; rec['c'] = C
    with open(path, 'wb') as f: f.write(hdr.encode()); f.write(rec.tobytes())


def read_ply_xyzrgb(path):
    import open3d as o3d
    pc = o3d.io.read_point_cloud(path)
    return np.asarray(pc.points).astype(np.float32), (np.asarray(pc.colors) * 255).round().astype(np.uint8)


# ---------------------------------------------------------------- kinematics from URDF
def _T(xyz, rpy):
    M = np.eye(4); M[:3, :3] = R.from_euler('xyz', rpy).as_matrix(); M[:3, 3] = xyz; return M


class ArmModel:
    """Serial chain base_link -> ur_arm_tool0 parsed from the URDF, plus swab tool offset."""

    def __init__(self, urdf_path=URDF_PATH, tool_len=CFG['swab_tool_length']):
        from urdf_parser_py.urdf import URDF
        import io, contextlib
        with contextlib.redirect_stderr(io.StringIO()):
            u = URDF.from_xml_string(open(urdf_path).read())
        self.fixed_pre = np.eye(4); self.joints = []   # list of (T_origin, axis) for revolute, fixed folded in
        pending = np.eye(4)
        for jn in u.get_chain('base_link', 'ur_arm_tool0', links=False):
            j = u.joint_map[jn]; To = _T(j.origin.xyz, j.origin.rpy)
            if j.type == 'fixed':
                pending = pending @ To
            else:
                self.joints.append((pending @ To, np.array(j.axis, float)))
                pending = np.eye(4)
        self.T_last = pending                                   # wrist_3 -> tool0
        self.T_tool = np.eye(4); self.T_tool[2, 3] = tool_len   # tool0 -> swab tip
        self.mount = self.joints[0][0] @ np.eye(4)              # base_link -> shoulder_pan frame (incl. inertia flip)
        # base_link -> ur_arm_base_link (shoulder origin for reach tests)
        self.shoulder_in_base = (self.joints[0][0] @ _T([0, 0, 0], [0, 0, 0]))[:3, 3]

    def fk_all(self, q):
        """Return list of 4x4 transforms (base_link frame) for each joint frame and the swab tip."""
        M = np.eye(4); frames = []
        for (To, ax), qi in zip(self.joints, q):
            M = M @ To; frames.append(M.copy())
            Rj = np.eye(4); Rj[:3, :3] = R.from_rotvec(ax * qi).as_matrix(); M = M @ Rj
        M = M @ self.T_last; frames.append(M.copy())          # tool0
        frames.append(M @ self.T_tool)                         # swab tip
        return frames

    def fk(self, q):
        return self.fk_all(q)[-1]

    def jacobian(self, q):
        F = self.fk_all(q); p = F[-1][:3, 3]; J = np.zeros((6, 6))
        for i, (To, ax) in enumerate(self.joints):
            z = F[i][:3, :3] @ ax; o = F[i][:3, 3]
            J[:3, i] = np.cross(z, p - o); J[3:, i] = z
        return J

    def ik(self, T_goal, seeds, iters=80, tol_p=2e-3, tol_r=2e-2, approach_only=True):
        """Damped least squares IK for the swab tip. approach_only: only the tool z-axis must match
        (rotation about the swab axis is free), which is how a swab is used."""
        best = None
        for q0 in seeds:
            q = np.array(q0, float)
            for _ in range(iters):
                F = self.fk(q); ep = T_goal[:3, 3] - F[:3, 3]
                if approach_only:
                    zc, zg = F[:3, 2], T_goal[:3, 2]; er = np.cross(zc, zg)
                else:
                    er = R.from_matrix(T_goal[:3, :3] @ F[:3, :3].T).as_rotvec()
                e = np.r_[ep, er]
                if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                    q = (q + np.pi) % (2 * np.pi) - np.pi
                    if abs(q[2]) <= np.pi:   # elbow limit +-180 deg
                        sv = np.linalg.svd(self.jacobian(q)[:3], compute_uv=False)
                        manip = float(sv.min() / sv.max())
                        if best is None or manip > best[1]: best = (q.copy(), manip)
                    break
                J = self.jacobian(q)
                if approach_only:
                    J = np.r_[J[:3], J[3:]]
                lam = 0.05
                dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
                q = q + np.clip(dq, -0.4, 0.4)
        return best   # (q, manipulability) or None


def pose_from_xy_yaw(x, y, yaw, z=0.0):
    M = np.eye(4); M[:3, :3] = R.from_euler('z', yaw).as_matrix(); M[:3, 3] = [x, y, z]; return M


def tool_goal_from_surface(p, n):
    """Swab tip at p, tool z pointing INTO the surface (along -n)."""
    z = -n / np.linalg.norm(n)
    x = np.cross([0, 0, 1], z)
    if np.linalg.norm(x) < 1e-3: x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x); y = np.cross(z, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, p; return M
