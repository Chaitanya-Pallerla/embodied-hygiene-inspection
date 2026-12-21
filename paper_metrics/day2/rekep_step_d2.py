# DAY-2 COPY (2026-12-01 scenes from out_day2/scenes.json); the original script is unchanged.
#!/usr/bin/env python3
"""ReKep (Huang et al., 2024) re-implementation of keypoint proposal + constraint solving for swab contact, 4 recorded scenes.

  rekep_step.py propose            SAM automatic masks + DINOv2 (small) features; per mask, k-means on [PCA(features), 3D position]
                                   -> pixel nearest each cluster centre; merge candidates closer than MERGE_M in 3D; number them
  rekep_step.py run <scene> <code.py>   the VLM's constraint function(s) for the single 'touch' stage, solved for the swab-tip
                                   position with scipy (several starts), as ReKep's subgoal solver does
Runs in paper_metrics/venv_moka. Output: paper_metrics/out/rekep/. Robot-mask filtering of the original is not available here:
keypoints on the robot's own swab holder are kept (noted in the paper).
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, sys, json, re, numpy as np, cv2

ROOT = (REPO_ROOT + ''); PM = os.path.join(ROOT, 'paper_metrics/out_day2')
OUT = os.path.join(PM, 'rekep'); os.makedirs(OUT, exist_ok=True)
QDIR = '/tmp/swab_vlm/vlm_queries_day2'; os.makedirs(QDIR, exist_ok=True)
SC = json.load(open(os.path.join(PM, 'scenes.json'))); SP = os.path.join(OUT, 'state.json')
K_PER_MASK, MERGE_M, MIN_MASK, MAX_MASK_FRAC, MAX_KP = 5, 0.05, 400, 0.5, 200
BOUNDS0 = np.array([[0.15, 1.65], [-0.95, 0.65], [-0.20, 1.50]])   # workspace filter as in ReKep (same bounds as VoxPoser)
WIDE = {'d2_table_leg': np.array([[0.15, 5.15], [-2.75, 0.65], [-0.20, 1.50]])}   # far scene: widened, as for VoxPoser


def backproject(us, vs, D, K, Rc, Pc):
    z = D[vs, us]; ray = np.linalg.inv(K) @ np.vstack([us, vs, np.ones_like(us)]); return (Pc[:, None] + Rc @ (ray * z)).T


def kmeans(X, k, it=30, seed=0):
    rng = np.random.default_rng(seed); C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(it):
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)
        C = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
    return C, lab


def propose():
    import torch
    from PIL import Image
    from transformers import pipeline, AutoImageProcessor, AutoModel
    gen = pipeline('mask-generation', model='facebook/sam-vit-base', device=-1)
    dp = AutoImageProcessor.from_pretrained('facebook/dinov2-small'); dm = AutoModel.from_pretrained('facebook/dinov2-small')
    S = {}
    for k, s in SC.items():
        bgr = cv2.imread(s['img']); H, W = bgr.shape[:2]; img = Image.fromarray(bgr[:, :, ::-1])
        D = cv2.imread(s['depth'], -1).astype(float) / 1000.0; Kc = np.array(s['K']); Rc, Pc = np.array(s['cam_R']), np.array(s['cam_P'])
        masks = gen(img, points_per_batch=64)['masks']
        # DINOv2 patch features at 448x336 (patch 14) -> upsample to the image
        x = dp(images=img.resize((448, 336)), return_tensors='pt', do_resize=False, do_center_crop=False)
        with torch.no_grad(): f = dm(**x).last_hidden_state[0, 1:].reshape(24, 32, -1).numpy()
        F = cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR) if f.shape[-1] <= 512 else None
        if F is None: F = np.stack([cv2.resize(f[:, :, i], (W, H)) for i in range(f.shape[-1])], -1)
        BOUNDS = WIDE.get(k, BOUNDS0); cands = []
        for m in masks:
            m = np.asarray(m, bool) & (D > 0.1); n = int(m.sum())
            if n < MIN_MASK or n > MAX_MASK_FRAC * H * W: continue
            vs, us = np.nonzero(m); P = backproject(us, vs, D, Kc, Rc, Pc); feat = F[vs, us]
            feat = feat - feat.mean(0); _, _, Vt = np.linalg.svd(feat[:: max(1, len(feat) // 4000)], full_matrices=False)
            fp = feat @ Vt[:3].T; fp = (fp - fp.min(0)) / (np.ptp(fp, 0) + 1e-9); pp = (P - P.min(0)) / (np.ptp(P, 0) + 1e-9)
            X = np.c_[fp, pp]; C, lab = kmeans(X, min(K_PER_MASK, len(X)))
            for j in range(len(C)):
                idx = np.where(lab == j)[0]
                if len(idx) == 0: continue
                i = idx[np.argmin(((X[idx] - C[j]) ** 2).sum(1))]
                if np.all((P[i] >= BOUNDS[:, 0]) & (P[i] <= BOUNDS[:, 1])): cands.append((int(us[i]), int(vs[i]), P[i]))
        # merge close candidates in 3D (ReKep: mean-shift style merge), keep at most MAX_KP
        kept = []
        for u, v, p in cands:
            if all(np.linalg.norm(p - q[2]) > MERGE_M for q in kept): kept.append((u, v, p))
        kept = kept[:MAX_KP]
        q = bgr.copy()
        for n, (u, v, p) in enumerate(kept):
            t = str(n); cv2.circle(q, (u, v), 4, (0, 0, 255), -1)
            (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1); x0, y0 = u + 5, v - 5
            cv2.rectangle(q, (x0 - 2, y0 - th - 2), (x0 + tw + 2, y0 + 3), (255, 255, 255), -1)
            cv2.putText(q, t, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        qp = os.path.join(QDIR, f'rekep_{k}.png'); cv2.imwrite(qp, q)
        S[k] = dict(obj=s['obj'], n_masks=len(masks), keypoints_px=[[u, v] for u, v, _ in kept], keypoints_bl=[np.round(p, 4).tolist() for _, _, p in kept], query=qp)
        print(k, 'masks', len(masks), 'keypoints', len(kept), '->', qp)
    json.dump(S, open(SP, 'w'), indent=1)


PROMPT = '''Here is an image of a robot's workspace with numbered keypoints (0..{n1}). The robot is a UR5e arm on a mobile base holding a swab;
the swab tip is the end-effector. Coordinates are metres in the robot frame (x forward, y left, z up).
Task: the robot will press a swab against {obj}. This is a single-stage task.
Write the subgoal constraint function(s) for stage 1, ReKep-style:
    def stage1_subgoal_constraint1(end_effector, keypoints):
        """<what it enforces>"""
        ...
        return cost
end_effector is np.array([x, y, z]) (the swab tip), keypoints is an np.array of shape ({n}, 3) indexed by the labels in the image.
A constraint is satisfied when cost <= 0. numpy is available as np. Use as few constraints as needed.
Reply with only the Python code inside one ```python block.
'''
BANNED = re.compile(r'\b(import|open|exec|eval|__|os\.|sys\.|subprocess|compile|globals|locals|getattr|setattr)\b')
if __name__ == '__main__':
    if sys.argv[1] == 'propose': propose()
    elif sys.argv[1] == 'prompt':
        S = json.load(open(SP)); k = sys.argv[2]; n = len(S[k]['keypoints_bl']); print(PROMPT.format(n=n, n1=n - 1, obj=SC[k]['obj']))
    elif sys.argv[1] == 'run':
        from scipy.optimize import minimize
        S = json.load(open(SP)); k = sys.argv[2]; code = open(sys.argv[3]).read(); rec = S[k]; rec['code'] = code
        _bare = re.sub(r'#[^\n]*', '', re.sub(r'("""|\'\'\')[\s\S]*?\1', '', code))   # day 2: check code only, not docstrings/comments ('open floor area' was refused)
        if BANNED.search(_bare): sys.exit('refused: generated code uses a disallowed construct')
        env = dict(np=np); exec(compile(code, 'rekep', 'exec'), env)
        fns = [env[f] for f in sorted(env) if re.match(r'stage1_subgoal_constraint\d+$', f)]
        KP = np.array(rec['keypoints_bl'])
        p0 = np.array(SC[k]['cam_P'])                     # current tool position (camera rides on the wrist)
        viol = lambda p: sum(max(float(f(p, KP)), 0.0) ** 2 for f in fns)
        obj = lambda p: 1e3 * viol(p) + 1e-3 * np.linalg.norm(p - p0)   # ReKep: satisfy constraints with minimal motion
        best = None
        for x0 in [p0] + list(KP):
            r = minimize(obj, x0, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-12, maxiter=8000))
            if best is None or r.fun < best.fun - 1e-12: best = r
        best.fun = viol(best.x)
        D = cv2.imread(SC[k]['depth'], -1).astype(float) / 1000.0; vs, us = np.nonzero(D > 0.1)
        cloud = backproject(us, vs, D, np.array(SC[k]['K']), np.array(SC[k]['cam_R']), np.array(SC[k]['cam_P']))
        rec.update(n_constraints=len(fns), solved_cost=float(best.fun), goal_bl=np.round(best.x, 3).tolist(),
                   dist_to_nearest_surface_mm=round(float(np.min(np.linalg.norm(cloud - best.x, axis=1))) * 1000, 1))
        S[k] = rec; json.dump(S, open(SP, 'w'), indent=1); print(k, {kk: rec[kk] for kk in ('n_constraints', 'solved_cost', 'goal_bl', 'dist_to_nearest_surface_mm')})
