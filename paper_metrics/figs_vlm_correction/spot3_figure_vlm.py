#!/usr/bin/env python3
"""Copy of the spot3 figure code (from the 2026-11-30 session) with VLA renamed to VLM correction.
Reads the run folder read-only; writes only to paper_metrics/figs_vlm_correction/."""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os; os.chdir(REPO_ROOT + "/nav_new/runs/2026-11-30_160508/touch_391")
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, cv2
L=json.load(open('lidar_leg_measurement.json')); V=json.load(open('vla.json')); P=json.load(open('plan.json')); M=json.load(open('vlm.json')); T=json.load(open('touch.json'))
fig=plt.figure(figsize=(16,9.5)); gs=fig.add_gridspec(2,3,hspace=0.18,wspace=0.06)
def img(ax,f,title):
    ax.imshow(cv2.imread(f)[:,:,::-1]); ax.set_title(title,fontsize=10.5,loc='left'); ax.axis('off')
img(fig.add_subplot(gs[0,0]),'map_offset_evidence.jpg','(a) Map targets projected into the live view:\n   they land on the door / floor -> map offset here')
img(fig.add_subplot(gs[0,1]),REPO_ROOT + '/paper_metrics/figs_vlm_correction/spot3_vlm_decision.jpg',f"(b) VLM correction: live target on the table leg\n   lidar + camera agree within {np.linalg.norm(V['correction_m'])*1000:.0f} mm")
img(fig.add_subplot(gs[0,2]),'pre_touch.jpg','(c) Wrist camera at pre-touch (10 cm):\n   swab aligned on the leg')
img(fig.add_subplot(gs[1,0]),'near_contact_2cm.jpg',f"(d) VLM after contact: '{M['verdict']}'\n   (image 2 cm after contact; camera USB dropout at contact)")
ax=fig.add_subplot(gs[1,1]); mt=np.array(L['map_target']); lg=np.array(L['leg_map']); rp=L['robot_pose']
ax.plot(*mt,'s',ms=12,mfc='none',mec='tab:red',mew=2,label='map target (stale)'); ax.plot(*lg,'o',ms=11,color='tab:green',label='real leg (lidar, 152 pts)')
ax.annotate('',xy=lg,xytext=mt,arrowprops=dict(arrowstyle='->',lw=2,color='k')); ax.text(*(mt+lg)/2+np.array([0.02,-0.05]),f"{L['map_error_mm']:.0f} mm",fontsize=11)
for pose,lab,c in [(rp,'robot at detection','tab:blue'),(P['base_pose'],'robot at touch','tab:purple')]:
    ax.arrow(pose[0],pose[1],0.25*np.cos(pose[2]),0.25*np.sin(pose[2]),head_width=0.06,color=c); ax.plot(pose[0],pose[1],'o',color=c,label=lab)
ax.set_aspect('equal'); ax.grid(alpha=.3); ax.legend(fontsize=8.5,loc='lower left'); ax.set_xlabel('map x (m)'); ax.set_ylabel('map y (m)'); ax.set_title('(e) Drift detected before contact (top view)',fontsize=10.5,loc='left')
ax=fig.add_subplot(gs[1,2]); ax.axis('off')
rows=[('Map -> real target error',f"{L['map_error_mm']:.0f} mm (lidar)"),('Lidar vs camera (VLM corr.)',f"{np.linalg.norm(V['correction_m'])*1000:.0f} mm"),
 ('Target height',f"{P['target_bl'][2]+0.132:.2f} m above floor"),('Pre-touch manipulability',f"{P['manip_pre']:.2f}"),('Max joint change',f"{P['max_joint_change_deg']} deg"),
 ('Contact found at',f"{T['contact']['d']*100:+.1f} cm from expected surface"),('Contact force (peak)',f"{np.linalg.norm(T['contact']['force']):.0f} N (stop threshold 5 N)"),
 ('VLM verdict',M['verdict'].replace('_',' ')),('Base re-approach','0.5 m straight reverse + 0.40 m arc R=0.9 m\n(no in-place rotation)')]
for i,(k,v) in enumerate(rows): ax.text(0,1-i*0.105,k,fontsize=10,weight='bold',va='top'); ax.text(0.52,1-i*0.105,v,fontsize=10,va='top')
ax.set_title('(f) Spot 3 (table leg, Zone 2) - key numbers',fontsize=10.5,loc='left')
fig.suptitle('Spot 3: VLM-corrected, force-guarded swab touch with VLM verification (Husky + UR5e, 2026-11-30)',fontsize=13,y=0.995)
fig.savefig(REPO_ROOT + '/paper_metrics/figs_vlm_correction/spot3_vlm_correction_touch.png',dpi=200,bbox_inches='tight'); fig.savefig(REPO_ROOT + '/paper_metrics/figs_vlm_correction/spot3_vlm_correction_touch.pdf',bbox_inches='tight')
json.dump(dict(spot='spot 3 (cand 391 table leg, Zone 2)',map_error_mm=L['map_error_mm'],lidar_camera_agreement_mm=round(float(np.linalg.norm(V['correction_m'])*1000),1),
 contact_offset_cm=T['contact']['d']*100,peak_force_N=round(float(np.linalg.norm(T['contact']['force'])),1),vlm=M['verdict'],vlm_correction_reason=V['reason'],vlm_reason=M['reason']),open(REPO_ROOT + '/paper_metrics/figs_vlm_correction/spot3_summary.json','w'),indent=1)
print('ok')