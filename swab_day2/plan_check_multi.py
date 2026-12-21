#!/usr/bin/env python3
"""Re-check a saved arm_touch plan (travel->pre path + approach line) against depth from SEVERAL remembered views at the same
base pose (each with its FK camera pose), not only the current camera view. 2026-12-01.
  plan_check_multi.py <touch_dir> f165,f110,...       -> min clearance of arm/camera points to any seen surface (target +-0.10 m excluded)
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os,sys,json,numpy as np,cv2,yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
ROOT=(REPO_ROOT + ''); sys.path.insert(0,ROOT+'/swab_new/scripts'); a=sys.argv; sys.argv=['x']
from swab_common import ArmModel
sys.argv=a; A=ArmModel(); FR=ROOT+'/swab_day2/2026-12-01/frames'; FLOOR_BL=-0.132
CAM_P=np.array([0.35,0.145,FLOOR_BL+0.853]); CAM_R=(Rot.from_euler('xyz',np.radians([-0.64,5.16,-0.03]))*Rot.from_euler('xyz',[-np.pi/2,0,-np.pi/2])).as_matrix()
QT=np.array(yaml.safe_load(open(ROOT+'/husky_arm/poses/travel_pose.yaml'))['positions_rad']); TC=np.eye(4); TC[:3,:3]=CAM_R; TC[:3,3]=CAM_P; CO=np.linalg.inv(A.fk_all(QT)[6])@TC
O=sys.argv[1]; P=json.load(open(O+'/plan.json')); tb=np.array(P['target_bl'])
def pts(q):
    F=A.fk_all(np.array(q)); p=[M[:3,3] for M in F]; s=[a_+t*(b_-a_) for a_,b_ in zip(p[1:-1],p[2:]) for t in np.linspace(0,1,10)]; return np.array(s+[(F[6]@CO)[:3,3]])
C=[]
for f in sys.argv[2].split(','):
    m=json.load(open(f'{FR}/{f}.json')); K=np.array(m['K']).reshape(3,3); R,Pc=(np.array(m['cam_R']),np.array(m['cam_P'])) if 'cam_R' in m else (CAM_R,CAM_P)
    D=cv2.imread(f'{FR}/{f}_depth.png',-1)[::2,::2].astype(float)*0.001; vv,uu=np.mgrid[0:480:2,0:640:2]; mm=(D>0.15)&(D<3.0)&(vv>=8)&(vv<472)&(uu>=8)&(uu<632); z=D[mm]   # image border rows/cols excluded: depth artefacts
    Q=np.stack([(uu[mm]-K[0,2])*z/K[0,0],(vv[mm]-K[1,2])*z/K[1,1],z],1)@R.T+Pc
    jn=['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint']
    d=dict(zip([n.replace('ur_arm_','') for n in m['joint_names']],m['q'])); qf=np.array([d[n] for n in jn])
    Q=Q[cKDTree(pts(qf)).query(Q)[0]>0.08]                       # drop the arm / swab / holder as seen in THIS view (its own joint angles)
    C.append(Q); print(f,'points',len(Q))
C=np.vstack(C); C=C[np.linalg.norm(C-tb,axis=1)>0.10]; C=C[C[:,2]>FLOOR_BL+0.03]
nb=cKDTree(C).query_ball_point(C,0.03,return_length=True); print('dropped isolated depth points (<5 neighbours within 3 cm):',int((nb<5).sum())); C=C[nb>=5]
own=pts(P['q_travel']); C=C[cKDTree(own).query(C)[0]>0.06]; T=cKDTree(C)
path=[np.array(P['q_travel'])+s*(np.array(P['q_pre'])-np.array(P['q_travel'])) for s in np.linspace(0,1,40)]
res=[]
for name,qs in (('travel->pre',path),('approach',[l['q'] for l in P['approach_line']])):
    best=(9,None,None)
    for i,q in enumerate(qs):
        d,j=T.query(pts(q)); k=int(np.argmin(d))
        if d[k]<best[0]: best=(float(d[k]),i,C[j[k]])
    res.append((name,best)); print('%-12s min clearance %.3f m at step %d, nearest surface point bl %s'%(name,best[0],best[1],np.round(best[2],2).tolist()))
