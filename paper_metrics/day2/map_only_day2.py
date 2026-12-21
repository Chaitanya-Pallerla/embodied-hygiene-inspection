#!/usr/bin/env python3
"""NEW (2026-12-01): best-case map-only target for the day-2 touched spots, using the 30 Nov map.
For each spot: the map segments Claude labelled as that kind of object (30 Nov labels); the map-only target is the point of those
segments NEAREST to where the swab really touched (an oracle choice, so this is a lower bound on the map-only miss).
Both points are in the map frame through the robot's localization, which is how a map-only plan would be executed.
Output: paper_metrics/out_day2/map_change/map_only_day2.json"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, json, numpy as np
R0 = (REPO_ROOT + ''); MD = f'{R0}/swab_new/data'; B = f'{R0}/swab_day2/2026-12-01/bundles'
X = np.load(os.environ['MAPXYZ']).astype(float) if os.environ.get('MAPXYZ') else np.asarray(__import__('open3d').io.read_point_cloud(f'{MD}/proc_cloud.ply').points)
SEG = np.load(f'{MD}/seg_ids.npy'); LAB = {l['id']: l for l in json.load(open(f'{MD}/vlm_labels.json'))['labels']}
legs = [i for i, l in LAB.items() if 'leg' in l['label'] and l['category'] == 'equipment_frame']
M = {'1002': ('stainless table leg (trough row)', legs), '1006': ('evisceration trough front panel', [72, 73, 75, 275, 272]),
     '1007': ('overhead shackle', [i for i, l in LAB.items() if l['category'] == 'shackle_line']),
     '1009': ('defeathering drum, outside', [129, 134, 35, 203]), '1013': ('defeathering drum, inside finger', [129, 134, 35, 203]),
     '1014': ('stainless table top', [i for i, l in LAB.items() if l['category'] == 'stainless_table']), '1015': ('carousel basin floor', [83, 306, 18])}
out = {}
for sp, (nm, segs) in M.items():
    g = np.array(json.load(open(f'{B}/{sp}/ground_truth.json'))['contact']['swab_tip_map'])
    m = np.isin(SEG, segs); d = np.linalg.norm(X[m] - g, axis=1); i = int(d.argmin()); sid = int(SEG[m][i])
    out[sp] = dict(target=nm, contact_tip_map=np.round(g, 3).tolist(), map_target=np.round(X[m][i], 3).tolist(), map_segment=sid,
                   map_label=LAB[sid]['label'], best_case_miss_mm=round(float(d[i]) * 1000))
    print(sp, nm, '->', sid, LAB[sid]['label'], out[sp]['best_case_miss_mm'], 'mm')
json.dump(out, open(f'{R0}/paper_metrics/out_day2/map_change/map_only_day2.json', 'w'), indent=1)
