#!/usr/bin/env python3
"""PIVOT (Nasiriany et al., 2024) re-implementation for swab-target selection on the 4 recorded scenes.

Iterative visual prompting: sample K candidate points from a 2D Gaussian, draw them as numbered marks on the image,
the VLM picks the best M for the instruction, refit the Gaussian to the picks, repeat for N iterations.
The VLM is a fresh Claude subagent per query that sees only the marked image and the instruction.

  pivot_step.py init                      create iteration-0 marked images for all scenes
  pivot_step.py update <scene> <ids...>   record the VLM's picks, refit, write the next marked image (or the final point)
State: paper_metrics/out/pivot/state.json; images for the VLM: <scratch>/vlm_queries/pivot_<scene>_it<i>.png
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, sys, json, numpy as np, cv2

ROOT = (REPO_ROOT + ''); R = os.path.join(ROOT, 'nav_new/runs')
OUT = os.path.join(ROOT, 'paper_metrics/out/pivot'); os.makedirs(OUT, exist_ok=True)
QDIR = '/tmp/swab_vlm/vlm_queries'; os.makedirs(QDIR, exist_ok=True)
K_CAND, M_BEST, N_IT, MIN_STD = 10, 3, 3, 8.0
SCENES = {
    'spot3': dict(img=f'{R}/2026-11-30_160508/touch_391/vla_input_raw.jpg', obj='the stainless steel table leg'),
    'spot1': dict(img=f'{R}/2026-11-30_160508/touch_75/vla_wrist_raw.jpg', obj='the trench drain grate in the floor'),
    'tabletop': dict(img=f'{R}/2026-11-30_171528/touch_191/vla_wrist_raw.jpg', obj='the top surface of the stainless steel table'),
    'cone': dict(img=f'{R}/2026-11-30_171528/touch_900/vla_wrist_raw.jpg', obj='the stainless steel deboning cone'),
}
SP = os.path.join(OUT, 'state.json')
COLORS = [(255, 64, 64), (64, 160, 255), (255, 200, 0), (0, 200, 120), (200, 80, 255), (255, 128, 0), (0, 220, 220), (255, 90, 180), (150, 200, 40), (120, 120, 255)]


def sample(mean, std, rng, W, H):
    pts = []
    while len(pts) < K_CAND:
        p = rng.normal(mean, std)
        if 8 <= p[0] < W - 8 and 8 <= p[1] < H - 8 and all(np.hypot(*(p - q)) > 14 for q in pts): pts.append(p)
    return np.array(pts)


def draw(scene, st):
    im = cv2.imread(SCENES[scene]['img']); it = st['it']
    for i, (u, v) in enumerate(st['cands'][-1]):
        u, v = int(u), int(v); c = COLORS[i % len(COLORS)][::-1]
        cv2.circle(im, (u, v), 13, (255, 255, 255), -1); cv2.circle(im, (u, v), 13, c, 3)
        t = str(i + 1); (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(im, t, (u - tw // 2, v + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    p = os.path.join(QDIR, f'pivot_{scene}_it{it}.png'); cv2.imwrite(p, im); return p


def load(): return json.load(open(SP)) if os.path.exists(SP) else {}


def save(S): json.dump(S, open(SP, 'w'), indent=1)


cmd = sys.argv[1]
if cmd == 'init':
    S = {}
    for k, sc in SCENES.items():
        im = cv2.imread(sc['img']); H, W = im.shape[:2]; rng = np.random.default_rng(abs(hash(k)) % 2 ** 32 if False else sum(map(ord, k)))
        mean, std = np.array([W / 2, H / 2]), np.array([W / 4, H / 4])
        st = dict(obj=sc['obj'], it=0, W=W, H=H, means=[mean.tolist()], stds=[std.tolist()], cands=[sample(mean, std, rng, W, H).tolist()], picks=[], seed=sum(map(ord, k)))
        S[k] = st; print(k, draw(k, st))
    save(S)
elif cmd == 'update':
    S = load(); k = sys.argv[2]; ids = [int(x) for x in sys.argv[3:]]; st = S[k]
    C = np.array(st['cands'][-1]); P = C[[i - 1 for i in ids]]; st['picks'].append(ids)
    mean = P.mean(axis=0); std = np.maximum(P.std(axis=0), MIN_STD)
    st['it'] += 1; st['means'].append(mean.tolist()); st['stds'].append(std.tolist())
    if st['it'] >= N_IT:
        st['final_pixel'] = C[ids[0] - 1].tolist(); st['final_mean'] = mean.tolist(); print(k, 'final pixel (top pick)', np.round(st['final_pixel'], 1), 'mean of picks', np.round(mean, 1))
    else:
        rng = np.random.default_rng(st['seed'] + st['it']); st['cands'].append(sample(mean, std, rng, st['W'], st['H']).tolist()); print(k, draw(k, st))
    S[k] = st; save(S)
