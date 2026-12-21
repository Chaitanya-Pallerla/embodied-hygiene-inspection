#!/usr/bin/env python3
"""Copy of the spot1 figure code (from the 2026-11-30 session) with VLA renamed to VLM correction.
Reads the run folder read-only; writes only to paper_metrics/figs_vlm_correction/."""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os; os.chdir(REPO_ROOT + "/nav_new/runs/2026-11-30_160508/touch_75")
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, cv2
V=json.load(open('vla.json')); M=json.load(open('vlm.json')); T=json.load(open('touch.json'))
fig=plt.figure(figsize=(17,5.6)); gs=fig.add_gridspec(1,4,wspace=0.05,width_ratios=[1,1,1,1.15])
def img(ax,f,title): ax.imshow(cv2.imread(f)[:,:,::-1]); ax.set_title(title,fontsize=10.5,loc='left'); ax.axis('off')
img(fig.add_subplot(gs[0,0]),'vla_wrist.jpg','(a) Wrist camera, 0.39 m above the drain:\n   map target lands on bare floor')
img(fig.add_subplot(gs[0,1]),REPO_ROOT + '/paper_metrics/figs_vlm_correction/spot1_vlm_decision.jpg',f"(b) VLM correction onto the grate\n   {V['correction_norm_mm']:.0f} mm (+74 fwd, -32 lat, +20 up)")
img(fig.add_subplot(gs[0,2]),'contact.jpg',"(c) VLM at contact: swab on the drain\n   frame at the grate edge")
ax=fig.add_subplot(gs[0,3]); ax.axis('off')
rows=[('Target','trench drain grate (Zone 3)'),('Map -> real target',f"{V['correction_norm_mm']:.0f} mm (wrist-camera VLM correction)"),('Contact found at',f"{T['contact']['d']*100:+.1f} cm from expected"),
('Contact force',f"{np.linalg.norm(T['contact']['force']):.0f} N"),('VLM verdict','on target: drain frame at the\ngrate edge, 1-3 cm short of bars'),('Base approach','route drive + 0.4 m straight\nreverse (no in-place rotation)'),('Arm','travel -> pre (115 deg shoulder),\nVLM-correction shift 15.6 deg, guarded touch')]
for i,(k,v) in enumerate(rows): ax.text(0,0.97-i*0.14,k,fontsize=10,weight='bold',va='top'); ax.text(0.50,0.97-i*0.14,v,fontsize=9.5,va='top')
ax.set_title('(d) Spot 1 - key numbers',fontsize=10.5,loc='left')
fig.suptitle('Spot 1: wrist-camera VLM correction and VLM-verified swab touch on a trench drain (2026-11-30)',fontsize=13,y=1.02)
fig.savefig(REPO_ROOT + '/paper_metrics/figs_vlm_correction/spot1_vlm_correction_touch.png',dpi=200,bbox_inches='tight'); fig.savefig(REPO_ROOT + '/paper_metrics/figs_vlm_correction/spot1_vlm_correction_touch.pdf',bbox_inches='tight')
json.dump(dict(spot='spot 1 (cand 75 trench drain, Zone 3)',vlm_correction_m=V['correction_m'],vlm_correction_norm_mm=V['correction_norm_mm'],contact_offset_cm=T['contact']['d']*100,
 peak_force_N=round(float(np.linalg.norm(T['contact']['force'])),1),vlm=M['verdict'],vlm_correction_reason=V['reason'],vlm_reason=M['reason']),open(REPO_ROOT + '/paper_metrics/figs_vlm_correction/spot1_summary.json','w'),indent=1); print('ok')