#!/usr/bin/env python3
# Renamed copy (VLA -> VLM correction); writes to a new *_vlm output folder, originals untouched.
# COPY of compile_comparison_day2.py with the operator's on-object check applied (agrees with Claude except 1006 trough: ReKep OFF).
"""Day-2 comparison table (7 scenes) + combined day 1 + day 2 table (11 scenes), same columns as compile_comparison.py.
Accuracy: out_day2/point_methods/results.json + visual on-object labels below. Cost: out_day2/call_results.csv (fresh Claude
subagent per VLM/LLM call, minus the day-2 calibration call). Vision CPU time: day-1 perception_timing.json (same models, same laptop).
Ours: day-2 logged 'select' calls (swab_day2/2026-12-01/cost_summary.json). Output: out_day2/comparison/{comparison.json, comparison.md}"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, json, csv, numpy as np
R0 = (REPO_ROOT + ''); PM = f'{R0}/paper_metrics/out_day2'; OUT = f'{PM}/comparison_human_vlm'; os.makedirs(OUT, exist_ok=True)
RES = {r['scene']: r['methods'] for r in json.load(open(f'{PM}/point_methods/results.json'))}
SCN = ['d2_table_leg', 'd2_trough_panel', 'd2_shackle', 'd2_drum_outside', 'd2_drum_inside', 'd2_table_top', 'd2_basin']
# on the intended object? judged visually by Claude from point_methods/<scene>.jpg (to be re-annotated by a human); order = SCN.
# None = no output to judge. 3D methods count only if the goal is also on a surface (<= 3 cm), as on day 1.
ON = dict(pivot=[0, 1, 0, 1, 1, 1, 1],                 # leg: 6.1 m deep, background table; shackle: wall gap (no depth)
          moka=[0, 0, 0, 1, 1, 1, 1],                  # leg: cart post (grounding picked the wrong object); trough: louvred grille 3 m away; shackle: wall 2.5 m
          voxposer_owlvit=[None, None, None, None, 0, 0, None],   # 5/7 no detection or text too long; inside: black cable; table top: 9 cm above
          voxposer_gdino=[None, 0, 0, 0, 0, 0, 1],     # trough: on the swab/gripper; shackle/drum: off-image goal; table top 9 cm above surface
          rekep=[0, 0, 0, 1, 1, 1, 0],                 # HUMAN CHECK 2026-12-01: trough ReKep -> OFF (operator);  leg: 13.5 cm behind the leg; shackle and basin: keypoint on the robot's own swab
          ours_claude=[1, 1, 1, 1, 1, 1, 1])
NOTES = {'pivot': 'shackle: pick in a depth hole', 'moka': 'Grounding-DINO box on the wrong object in 3/7',
         'voxposer_owlvit': '4 no detection, 1 query longer than the OWL-ViT 16-token text limit', 'voxposer_gdino': '1 too few 3D points (leg at 4.2 m)',
         'rekep': 'no robot-mask filter: 2/7 goals on its own swab'}
NAMES = dict(pivot='PIVOT', moka='MOKA', voxposer_owlvit='VoxPoser (OWL-ViT, as published)', voxposer_gdino='VoxPoser (Grounding-DINO)', rekep='ReKep', ours_claude='Ours (Claude, VLM correction)')
CALLS = dict(pivot=3, moka=1, voxposer_owlvit=1, voxposer_gdino=1, rekep=1, ours_claude=1)
PERC = dict(pivot=[], moka=['grounding_dino_tiny', 'sam_vit_b_box'], voxposer_owlvit=['owlvit_b32', 'sam_vit_b_box'], voxposer_gdino=['grounding_dino_tiny', 'sam_vit_b_box'],
            rekep=['sam_vit_b_automask', 'dinov2_small'], ours_claude=[])
T = json.load(open(f'{R0}/paper_metrics/out/cost/perception_timing.json'))
calls = list(csv.DictReader(open(f'{PM}/call_results.csv'))); cal = next(c for c in calls if c['method'] == 'calibration')
cal_ms, cal_tok = float(cal['ms']), float(cal['tokens'])
ours_cost = json.load(open(f'{R0}/swab_day2/2026-12-01/cost_summary.json'))['stages']['select']


def usable(m, i, x):
    if ON[m][i] is None or not x: return False
    if m in ('pivot', 'moka'): ok = x.get('depth_m') is not None
    elif m.startswith('voxposer') or m == 'rekep': ok = bool(x.get('on_a_surface'))
    else: ok = True
    return bool(ok and ON[m][i])


rows = {}
for m in NAMES:
    judged = [v for v in ON[m] if v is not None]
    use = [usable(m, i, RES[s].get(m)) for i, s in enumerate(SCN)]
    d = [RES[s][m]['dist_to_contact_mm'] for s in SCN if RES[s].get(m, {}).get('dist_to_contact_mm') is not None]
    du = [RES[s][m]['dist_to_contact_mm'] for i, s in enumerate(SCN) if use[i] and RES[s][m].get('dist_to_contact_mm') is not None]
    mc = 'voxposer' if m.startswith('voxposer') else m
    cs = [c for c in calls if c['method'] == mc]
    ps_ms, ps_tok = {}, {}
    for c in cs:
        ps_ms[c['scene']] = ps_ms.get(c['scene'], 0) + max(float(c['ms']) - cal_ms, 0); ps_tok[c['scene']] = ps_tok.get(c['scene'], 0) + max(float(c['tokens']) - cal_tok, 0)
    if m == 'ours_claude': lat, tok, wall = round(ours_cost['extra_ms_median'] / 1000, 2), round(ours_cost['extra_tokens_median']), round(ours_cost['ms_median'] / 1000, 2)
    else:
        lat = round(float(np.mean(list(ps_ms.values()))) / 1000, 2) if ps_ms else 0; tok = round(float(np.mean(list(ps_tok.values())))) if ps_tok else 0
        wall = round(float(np.mean([sum(float(c['ms']) for c in cs if c['scene'] == s) for s in SCN])) / 1000, 2) if cs else 0
    rows[m] = dict(name=NAMES[m], on_object=f'{sum(judged)}/{len(SCN)}', usable_3d_target=f'{sum(use)}/{len(SCN)}',
                   dist_to_contact_mm=dict(per_scene={s: RES[s].get(m, {}).get('dist_to_contact_mm') for s in SCN},
                                           median_all=float(np.median(d)) if d else None, median_usable=float(np.median(du)) if du else None),
                   vlm_calls_per_scene=CALLS[m], vlm_extra_s_per_scene=lat, vlm_wall_s_per_scene=wall, vlm_extra_tokens_per_scene=tok,
                   vision_models=PERC[m], vision_cpu_s_per_scene=round(sum(T[k]['mean_s'] for k in PERC[m]), 2), note=NOTES.get(m, ''))
# combined with day 1 (4 scenes): on-object and usable from the day-1 comparison.json
D1 = json.load(open(f'{R0}/paper_metrics/out/comparison_vlm/comparison.json'))['rows']
comb = {}
for m in NAMES:
    a = D1.get(m)
    if not a: continue
    f = lambda s: tuple(map(int, s.split('/')))
    o1, n1 = f(a['on_object']); u1, un1 = f(a['usable_3d_target']); o2, n2 = f(rows[m]['on_object']); u2, _ = f(rows[m]['usable_3d_target'])
    comb[m] = dict(name=NAMES[m], on_object=f'{o1 + o2}/{n1 + n2}', usable_3d_target=f'{u1 + u2}/{un1 + n2}')
json.dump(dict(day2=rows, combined_day1_day2=comb, calibration=dict(ms=cal_ms, tokens=cal_tok), notes=[
    'Scenes: the 7 day-2 selection images (1008 and 1009 share f238; GT = 1009 contact). Camera pose of f110/f165/f425 recomputed with the wrist_2 (frame 5) model; every method uses the same pose and depth.',
    'on_object: judged visually by Claude (the method under test for ours); needs independent human annotation.',
    'dist_to_contact: to where OUR swab touched (FK tip, moved into the selection base frame through the map); favours ours; d2_drum_inside contact was chosen later from a stand-off view (a neighbouring finger), so its distance is not meaningful.',
    'VoxPoser/ReKep workspace widened to x<=5.15 m for d2_table_leg only (target 4.5 m away).',
    'ReKep day-2 code filter checks code without docstrings (2 programs were refused for the word "open" in a docstring).',
    'VLM cost: fresh Claude subagent per call, calls of one round ran in parallel; extra = minus the calibration call (read the image, reply OK). Ours: median of the 16 logged day-2 select calls (same method).',
    'Vision CPU s: day-1 per-image timing of the same models on the same laptop CPU (model loading excluded).']), open(f'{OUT}/comparison.json', 'w'), indent=1)
L = ['| Method | On object | Usable 3D target | Dist. to our contact, median of usable (mm) | VLM calls / scene | VLM extra time / scene (s) | Extra tokens / scene | Vision models (CPU s / scene) | Failure notes |', '|---|---|---|---|---|---|---|---|---|']
for m, r in rows.items():
    L.append(f"| {r['name']} | {r['on_object']} | {r['usable_3d_target']} | {r['dist_to_contact_mm']['median_usable'] if r['dist_to_contact_mm']['median_usable'] is not None else 'n/a'} | {r['vlm_calls_per_scene']} | "
             f"{r['vlm_extra_s_per_scene']} | {r['vlm_extra_tokens_per_scene']} | {', '.join(r['vision_models']) or 'none'} ({r['vision_cpu_s_per_scene']}) | {r['note']} |")
L += ['', '**Day 1 + day 2 (11 scenes)**', '', '| Method | On object | Usable 3D target |', '|---|---|---|'] + [f"| {c['name']} | {c['on_object']} | {c['usable_3d_target']} |" for c in comb.values()]
open(f'{OUT}/comparison.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
