#!/usr/bin/env python3
"""Paper-style figure: the 30 Nov occupancy grid with the day-2 contacts (drum, trough, basin).
Read-only inputs: swab_new/data/{map.pgm, map.yaml, seg_ids.npy, vlm_labels.json}, mapxyz cache (MAPXYZ env) of proc_cloud.ply,
out_day2/map_change/{map_only_day2.json, new_clusters.csv}. Output: out_day2/map_change/grid_30nov_vs_day2_contacts_v2.{png,pdf}"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, json, csv, numpy as np, cv2, yaml
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
R0 = (REPO_ROOT + ''); MD = f'{R0}/swab_new/data'; OUT = f'{R0}/paper_metrics/out_day2/map_change'
Y = yaml.safe_load(open(f'{MD}/map.yaml')); res = Y['resolution']; x0, y0 = Y['origin'][:2]
G = cv2.imread(f'{MD}/map.pgm', cv2.IMREAD_GRAYSCALE); H, W = G.shape
cls = np.full(G.shape, 1, np.uint8); cls[G >= 250] = 0; cls[G <= 50] = 2          # 0 free, 1 unknown, 2 occupied
X = np.load(os.environ['MAPXYZ']).astype(float); SEG = np.load(f'{MD}/seg_ids.npy')
MO = json.load(open(f'{OUT}/map_only_day2.json')); NC = list(csv.DictReader(open(f'{OUT}/new_clusters.csv')))
C_FREE, C_UNK, C_OCC = '#fbfaf7', '#d9dce1', '#2f3542'; C_SEG, C_NEW, C_HIT = '#1f8a9e', '#f08c00', '#d62828'
cmap = ListedColormap([C_FREE, C_UNK, C_OCC])
P = [dict(title='(a) Defeathering drum moved', spots=['1009', '1013'], segs=[129, 134, 35, 203], seglab='drum as labelled in the 30 Nov map',
          note='No drum in the 30 Nov map here: 1009 is on\nfree floor, 1013 on cells the map gives to the\nPortacool cooler / end wall. Orange: drum\nsurfaces seen on 1 Dec where the map was free.', new=True, win=(18.6, 23.1, 0.6, 5.1)),
     dict(title='(b) Evisceration trough', spots=['1006'], segs=[72, 73, 75, 275, 272], seglab='trough as labelled in the map',
          note='1006 (trough panel) is in an area\nthe 30 Nov map never saw.', new=False, win=None),
     dict(title='(c) Carousel basin', spots=['1015'], segs=[83, 306, 18], seglab='carousel / basin as labelled in the map',
          note='1015 (basin floor) is in an area\nthe 30 Nov map never saw.', new=False, win=None)]
fig, axs = plt.subplots(1, 3, figsize=(15, 5.9), gridspec_kw=dict(wspace=0.08))
for ax, p in zip(axs, P):
    S = X[np.isin(SEG, p['segs'])][:, :2]; c = np.array([MO[s]['contact_tip_map'][:2] for s in p['spots']])
    if p['win'] is None:
        lo = np.minimum(S.min(0), c.min(0)); hi = np.maximum(S.max(0), c.max(0)); cen = (lo + hi) / 2; half = max(hi - lo) / 2 + 1.0
        p['win'] = (cen[0] - half, cen[0] + half, cen[1] - half, cen[1] + half)
    ax.set_facecolor(C_UNK)
    ax.imshow(cls, cmap=cmap, vmin=0, vmax=2, extent=[x0, x0 + W * res, y0, y0 + H * res], origin='upper', interpolation='nearest')
    sub = S[np.random.default_rng(0).choice(len(S), min(len(S), 6000), replace=False)]
    ax.scatter(sub[:, 0], sub[:, 1], s=2, c=C_SEG, alpha=.55, lw=0, rasterized=True)
    if p['new']:
        for r in NC:
            cc = json.loads(r['centroid']); ex = json.loads(r['extent_m']); hz = json.loads(r['height_above_floor_m'])
            if p['win'][0] < cc[0] < p['win'][1] and p['win'][2] < cc[1] < p['win'][3] and hz[0] < 1.0:
                ax.add_patch(Rectangle((cc[0] - ex[0] / 2, cc[1] - ex[1] / 2), ex[0], ex[1], fc=C_NEW, ec='#9c5700', alpha=.75, lw=1.2, zorder=3))
        m = S.mean(0); t = c.mean(0)
        ax.add_patch(FancyArrowPatch(m, t + (t - m) / np.linalg.norm(t - m) * -0.25, arrowstyle='-|>', mutation_scale=18, lw=2, color='#444444', zorder=4))
        d = [MO[s]['best_case_miss_mm'] / 1000 for s in p['spots']]
        mid = (m + t) / 2; ax.text(mid[0] + 0.15, mid[1], f'{min(d):.1f}–{max(d):.1f} m', fontsize=11, weight='bold', color='#333333',
                                  bbox=dict(fc='white', ec='none', alpha=.85, pad=2), zorder=5)
    for s, q in zip(p['spots'], c):
        ax.plot(*q, 'o', ms=13, mfc=C_HIT, mec='white', mew=2, zorder=6)
        off = {'1009': (-0.75, -0.05), '1013': (0.3, 0.12)}.get(s, (0.25, 0.2))
        ax.annotate(s, q, q + np.array(off), fontsize=10.5, weight='bold', color=C_HIT, zorder=7,
                    bbox=dict(fc='white', ec=C_HIT, lw=1, boxstyle='round,pad=0.2'))
    w = p['win']; ax.set_xlim(w[0], w[1]); ax.set_ylim(w[2], w[3]); ax.set_aspect('equal')
    ax.set_title(p['title'], loc='left', fontsize=12.5, weight='bold', pad=8)
    top_note = p['new']; ax.text(0.02, 0.98 if top_note else 0.02, p['note'], transform=ax.transAxes, fontsize=9.5, va='top' if top_note else 'bottom', bbox=dict(fc='white', ec='#bbbbbb', alpha=.92, boxstyle='round,pad=0.4'), zorder=8)
    sb = w[0] + (w[1] - w[0]) * 0.96 - 1; yb = w[2] + (w[3] - w[2]) * (0.06 if p['new'] else 0.93)
    ax.plot([sb, sb + 1], [yb, yb], color='k', lw=3, solid_capstyle='butt', zorder=8); ax.add_patch(Rectangle((sb - 0.12, yb - 0.08 * (w[3] - w[2]) / 4.5), 1.24, 0.30 * (w[3] - w[2]) / 4.5, fc='white', ec='none', alpha=.85, zorder=7)); ax.text(sb + 0.5, yb + 0.06 * (w[3] - w[2]) / 4.5, '1 m', ha='center', fontsize=9.5, zorder=8)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color('#888888')
H_ = [Patch(fc=C_FREE, ec='#999999', label='free (30 Nov)'), Patch(fc=C_OCC, label='occupied (30 Nov)'), Patch(fc=C_UNK, label='never seen by the map'),
      Line2D([], [], marker='o', ls='', mfc=C_SEG, mec='none', ms=7, label='object as labelled in the map'),
      Patch(fc=C_NEW, ec='#9c5700', label='new surface seen on 1 Dec'),
      Line2D([], [], marker='o', ls='', mfc=C_HIT, mec='white', mew=1.5, ms=11, label='day-2 swab contact')]
fig.legend(handles=H_, loc='lower center', ncol=3, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.0))
fig.suptitle('30 Nov map versus where the robot actually swabbed on 1 Dec', fontsize=14, y=0.995); fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.13)
fig.savefig(f'{OUT}/grid_30nov_vs_day2_contacts_v2.png', dpi=200, bbox_inches='tight'); fig.savefig(f'{OUT}/grid_30nov_vs_day2_contacts_v2.pdf', bbox_inches='tight')
print('ok', [p['win'] for p in P])
