#!/usr/bin/env python3
"""Export per-scene camera intrinsics/pose, image/depth paths, GT tip and our target to out/scenes.json (for the venv baselines)."""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, sys, json, numpy as np, importlib.util
ROOT = (REPO_ROOT + ''); sys.argv = ['x']
spec = importlib.util.spec_from_file_location('mvo', os.path.join(ROOT, 'paper_metrics/offline_map_vs_ours.py')); mvo = importlib.util.module_from_spec(spec); spec.loader.exec_module(mvo)
res = {r['scene']: r for r in json.load(open(os.path.join(ROOT, 'paper_metrics/out/map_vs_ours/results.json')))}
OBJ = dict(spot3='the stainless steel table leg', spot1='the trench drain grate in the floor', tabletop='the top surface of the stainless steel table', cone='the stainless steel deboning cone')
out = {}
for sc in mvo.SC:
    d = sc['d']
    if sc['img'] == 'vla_wrist':
        lw = json.load(open(os.path.join(d, 'look_wrist.json'))); Rc, Pc = np.array(lw['cam_R']), np.array(lw['cam_P'])
    else: Rc, Pc = mvo.CAM_R, mvo.CAM_P
    r = res[sc['name']]
    out[sc['key']] = dict(name=sc['name'], obj=OBJ[sc['key']], img=os.path.join(d, sc['img'] + '_raw.jpg'), depth=os.path.join(d, sc['img'] + '_depth.png'),
                         K=mvo.K.tolist(), cam_R=Rc.tolist(), cam_P=Pc.tolist(), gt_tip_bl=r['gt_tip_bl'], ours_bl=r['methods']['ours_claude']['target_bl'])
json.dump(out, open(os.path.join(ROOT, 'paper_metrics/out/scenes.json'), 'w'), indent=1); print('ok', list(out))
