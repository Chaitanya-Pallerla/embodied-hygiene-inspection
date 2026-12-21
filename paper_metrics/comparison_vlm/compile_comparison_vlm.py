#!/usr/bin/env python3
# Renamed copy (VLA -> VLM correction); writes to a new *_vlm output folder, originals untouched.
"""Combine accuracy (point_methods/results.json + visual on-object labels), VLM latency/tokens (cost/vlm_calls.json) and
vision-model compute (cost/perception_timing.json) into one comparison table: out/comparison/{comparison.json, comparison.md}."""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, json, numpy as np
PM = (REPO_ROOT + '/paper_metrics/out'); OUT = os.path.join(PM, 'comparison_vlm'); os.makedirs(OUT, exist_ok=True)
R = {r['scene'].split(' (')[0]: r['methods'] for r in json.load(open(f'{PM}/point_methods/results.json'))}
C = json.load(open(f'{PM}/cost/vlm_calls.json')); T = json.load(open(f'{PM}/cost/perception_timing.json'))
SCN = ['Spot 3 table leg', 'Spot 1 trench drain', 'Table top', 'Deboning cone']
# visual labels (judged by Claude from the marked images; to be re-annotated by a human): on the intended object?
ON = dict(map_only=[0, 0, 1, None], pivot=[1, 1, 1, 0], moka=[1, 1, 1, 1], voxposer_owlvit=[0, 0, 1, 0], voxposer_gdino=[1, 1, 0, 0], rekep=[1, 1, 1, 1], ours_claude=[1, 1, 1, 1])
cal_img = next(c for c in C['calibration'] if 'image' in c['kind'] and 'one' in c['kind'])
PERC = dict(map_only=[], pivot=[], moka=['grounding_dino_tiny', 'sam_vit_b_box'], voxposer_owlvit=['owlvit_b32', 'sam_vit_b_box'],
            voxposer_gdino=['grounding_dino_tiny', 'sam_vit_b_box'], rekep=['sam_vit_b_automask', 'dinov2_small'], ours_claude=[])
CALLS = dict(map_only=0, pivot=3, moka=1, voxposer_owlvit=1, voxposer_gdino=1, rekep=1, ours_claude=1)
NAMES = dict(map_only='Map-only', pivot='PIVOT', moka='MOKA', voxposer_owlvit='VoxPoser (OWL-ViT, as published)', voxposer_gdino='VoxPoser (Grounding-DINO)', rekep='ReKep', ours_claude='Ours (Claude, VLM correction)')
rows = {}
for m in NAMES:
    on = [x for x in ON[m] if x is not None]
    usable = []
    for i, s in enumerate(SCN):
        x = R[s].get(m, {})
        if m in ('pivot', 'moka'): ok = x.get('depth_m') is not None
        elif m.startswith('voxposer') or m == 'rekep': ok = bool(x.get('on_a_surface'))
        elif m == 'map_only': ok = False          # spot 3 hidden/no depth, spot 1 wrong object, table top no depth
        else: ok = True
        if m == 'map_only' and not x: continue
        usable.append(bool(ok) and bool(ON[m][i]))
    d = [R[s][m]['dist_to_contact_mm'] for s in SCN if R[s].get(m, {}).get('dist_to_contact_mm') is not None]
    calls = [c for c in C['calls'] if c['method'] == m.split('_')[0] and (m != 'voxposer_gdino')] if m not in ('map_only', 'ours_claude') else []
    if m.startswith('voxposer'): calls = [c for c in C['calls'] if c['method'] == 'voxposer']        # same generated code for both detectors
    per_scene_ms = {}; per_scene_tok = {}
    for c in calls:
        per_scene_ms[c['scene']] = per_scene_ms.get(c['scene'], 0) + max(c['ms'] - cal_img['ms'], 0)
        per_scene_tok[c['scene']] = per_scene_tok.get(c['scene'], 0) + max(c['tokens'] - cal_img['tokens'], 0)
    perc_s = sum(T[k]['mean_s'] for k in PERC[m]) if PERC[m] else 0.0
    rows[m] = dict(name=NAMES[m], on_object=f'{sum(on)}/{len(on)}', usable_3d_target=f'{sum(usable)}/{len(usable)}',
                   dist_to_contact_mm=dict(per_scene={s: R[s].get(m, {}).get('dist_to_contact_mm') for s in SCN}, median=float(np.median(d)) if d else None),
                   vlm_calls_per_scene=CALLS[m],
                   vlm_latency_s_per_scene=round(float(np.mean(list(per_scene_ms.values()))) / 1000, 2) if per_scene_ms else None,
                   vlm_tokens_per_scene=round(float(np.mean(list(per_scene_tok.values())))) if per_scene_tok else None,
                   vision_models=PERC[m], vision_cpu_s_per_scene=round(perc_s, 2))
json.dump(dict(rows=rows, notes=[
    'on_object: judged visually by Claude (the method under test for "ours"); needs independent human annotation.',
    'dist_to_contact: to where OUR swab touched (spots 3, 1 and the cone); it favours ours and is not an error for valid alternative points (e.g. grate bars on spot 1).',
    'VLM latency/tokens: fresh Claude subagent per call minus a calibration call that only reads the same-size image and replies OK; ours ran in the live session and was not logged (1 call, 1 image).',
    'Vision CPU time: mean per image on the laptop CPU (the 4 GB GPU ran out of memory); model loading excluded.']), open(f'{OUT}/comparison.json', 'w'), indent=1)
L = ['| Method | On object | Usable 3D target | Dist. to our contact, median (mm) | VLM calls / scene | VLM time / scene (s) | Extra tokens / scene | Vision models (CPU s / scene) |', '|---|---|---|---|---|---|---|---|']
for m, r in rows.items():
    L.append(f"| {r['name']} | {r['on_object']} | {r['usable_3d_target']} | {r['dist_to_contact_mm']['median'] if r['dist_to_contact_mm']['median'] is not None else 'n/a'} | {r['vlm_calls_per_scene']} | "
             f"{r['vlm_latency_s_per_scene'] if r['vlm_latency_s_per_scene'] is not None else ('not logged' if m == 'ours_claude' else '0')} | "
             f"{r['vlm_tokens_per_scene'] if r['vlm_tokens_per_scene'] is not None else ('not logged' if m == 'ours_claude' else '0')} | "
             f"{', '.join(r['vision_models']) or 'none'} ({r['vision_cpu_s_per_scene']}) |")
open(f'{OUT}/comparison.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
