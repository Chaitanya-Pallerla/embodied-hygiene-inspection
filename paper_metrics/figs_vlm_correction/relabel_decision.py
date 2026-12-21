#!/usr/bin/env python3
"""Copy of the vla_decision.jpg overlays with the green line 'VLA corrected (N mm)' re-drawn as 'VLM correction (N mm)'.
The old green text is replaced with pixels of the raw frame (same image, no overlay); the originals are not touched.
Same font/position as arm_touch.py line 257: (8, 48), FONT_HERSHEY_SIMPLEX 0.6, thickness 2, green."""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import sys, json, numpy as np, cv2
R = REPO_ROOT + '/nav_new/runs/'
OUT = REPO_ROOT + '/paper_metrics/figs_vlm_correction/'
for name, d, raw in [('spot3', '2026-11-30_160508/touch_391', 'vla_input_raw.jpg'), ('spot1', '2026-11-30_160508/touch_75', 'vla_wrist_raw.jpg')]:
    dec = cv2.imread(R + d + '/vla_decision.jpg'); rw = cv2.imread(R + d + '/' + raw)
    mm = None
    try: mm = json.load(open(R + d + '/vla.json'))['correction_norm_mm']
    except Exception: pass
    if mm is None: mm = 1000 * float(np.linalg.norm(json.load(open(R + d + '/vla.json'))['correction_m']))
    box = (slice(28, 58), slice(0, 330)); a = dec[box].astype(int)
    green = (a[:, :, 1] > 140) & (a[:, :, 2] < 120) & (a[:, :, 0] < 120)
    m = cv2.dilate(green.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    sub = dec[box]; sub[m] = rw[box][m]; dec[box] = sub
    cv2.putText(dec, f'VLM correction ({mm:.0f} mm)', (8, 48), 0, 0.6, (0, 255, 0), 2)
    cv2.imwrite(OUT + f'{name}_vlm_decision.jpg', dec, [cv2.IMWRITE_JPEG_QUALITY, 95]); print(name, round(mm))
