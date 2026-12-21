#!/usr/bin/env python3
"""Add a marker legend band under the comparison images (does not touch the originals).
# Copy with VLA renamed (only the map-vs-ours legend used that word); writes to paper_metrics/figs_vlm_correction/map_vs_ours_legend/.

  in : out/point_methods/<scene>.jpg   (PIVOT/MOKA/VoxPoser/ReKep figure)
       out/map_vs_ours/<scene>.jpg     (map-only vs ours figure)
  out: out/point_methods_legend/<scene>.jpg, out/map_vs_ours_legend/<scene>.jpg
Markers drawn the same way as eval_point_methods.py / offline_map_vs_ours.py. Entries whose marker is not in
this image are listed in grey with '(not in view)' or '(none)'.
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, json, numpy as np, cv2

PM = (REPO_ROOT + '/paper_metrics/out')
SCN = dict(spot3='Spot 3', spot1='Spot 1', tabletop='Table top', cone='Deboning')
W, H = 640, 480


def draw(img, m, u, v, s=1.0):
    if m == 'map_only': cv2.drawMarker(img, (u, v), (0, 0, 230), cv2.MARKER_TILTED_CROSS, int(22 * s), 3)
    elif m == 'uncorrected_input': cv2.drawMarker(img, (u, v), (230, 120, 0), cv2.MARKER_TILTED_CROSS, int(22 * s), 3)
    elif m == 'pivot': cv2.drawMarker(img, (u, v), (255, 0, 200), cv2.MARKER_SQUARE, int(18 * s), 3)
    elif m == 'moka': cv2.drawMarker(img, (u, v), (0, 160, 255), cv2.MARKER_TRIANGLE_UP, int(20 * s), 3)
    elif m == 'voxposer_gdino': cv2.drawMarker(img, (u, v), (255, 200, 0), cv2.MARKER_TRIANGLE_DOWN, int(20 * s), 3)
    elif m == 'rekep': cv2.drawMarker(img, (u, v), (60, 60, 255), cv2.MARKER_STAR, int(20 * s), 2)
    elif m == 'ours_claude': cv2.circle(img, (u, v), int(12 * s), (0, 220, 255), 3); cv2.circle(img, (u, v), 3, (0, 0, 255), -1)
    elif m == 'contact': cv2.drawMarker(img, (u, v), (40, 200, 40), cv2.MARKER_DIAMOND, int(18 * s), 2)


NAMES = dict(map_only='Map-only', uncorrected_input='Uncorrected estimate (before VLM correction)', pivot='PIVOT', moka='MOKA',
             voxposer_gdino='VoxPoser (Grounding-DINO)', rekep='ReKep', ours_claude='Ours (Claude, VLM correction)', contact='Swab tip at contact')


def inview(px): return px is not None and 0 <= px[0] < W and 0 <= px[1] < H


def contact_px(path_jpg, scene_row):
    # the contact diamond exists only where a ground-truth tip was recorded (spots 3, 1 and the cone)
    return scene_row.get('gt_tip_bl') is not None


def legend(img, entries, ncol):
    rows = (len(entries) + ncol - 1) // ncol; lh = 30; band = np.full((rows * lh + 14, img.shape[1], 3), 255, np.uint8)
    cw = img.shape[1] // ncol
    for i, (m, label, present) in enumerate(entries):
        r, c = i % rows, i // rows; x, y = c * cw + 20, 7 + r * lh + lh // 2
        draw(band, m, x, y, 0.8)
    # text with a real sans font (OpenCV's Hershey font makes 'Map' read like 'Mop' at small size)
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
    pil = Image.fromarray(band[:, :, ::-1].copy()); dr = ImageDraw.Draw(pil)
    for i, (m, label, present) in enumerate(entries):
        r, c = i % rows, i // rows; x, y = c * cw + 20, 7 + r * lh + lh // 2
        dr.text((x + 20, y), label, font=font, fill=(25, 25, 25) if present else (140, 140, 140), anchor='lm')
    band = np.ascontiguousarray(np.array(pil)[:, :, ::-1])
    cv2.line(band, (0, 0), (band.shape[1], 0), (200, 200, 200), 1)
    return np.vstack([img, band])


mvo = {r['scene']: r for r in json.load(open(f'{PM}/map_vs_ours/results.json'))}
pmr = {r['scene']: r for r in json.load(open(f'{PM}/point_methods/results.json'))}
for sub, res, order, ncol in [('map_vs_ours', mvo, ['map_only', 'uncorrected_input', 'ours_claude', 'contact'], 1)]:
    od = (REPO_ROOT + '/paper_metrics/figs_vlm_correction/' + sub + '_legend'); os.makedirs(od, exist_ok=True)
    for k, pre in SCN.items():
        row = next(r for n, r in res.items() if n.startswith(pre)); M = row['methods']
        gt = mvo[next(n for n in mvo if n.startswith(pre))].get('gt_tip_bl')
        ent = []
        for m in order:
            if m == 'contact':
                ent.append((m, NAMES[m] if gt is not None else NAMES[m] + ' (none: missed)', gt is not None)); continue
            if m not in M: ent.append((m, NAMES[m] + ' (none)', False)); continue
            p = M[m].get('pixel'); ok = inview(p); lab = NAMES[m] if ok else NAMES[m] + (' (not in view)' if p else ' (no target)')
            q = M.get('uncorrected_input', {}).get('pixel')
            if sub == 'map_vs_ours' and m == 'map_only' and p and q and np.hypot(p[0] - q[0], p[1] - q[1]) < 3: lab += ' (same point as blue)'
            ent.append((m, lab, ok))
        img = cv2.imread(f'{PM}/{sub}/{k}.jpg'); cv2.imwrite(f'{od}/{k}.jpg', legend(img, ent, ncol), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(sub, k, [(e[1]) for e in ent])
