#!/usr/bin/env python3
"""Clearance of the path CURRENT -> [via deltas] -> TRAVEL against the floor-calibrated travel view f387, moved into the
CURRENT base pose through the map (the base may have moved since). 2026-12-01.  usage: check_travel_calib.py "via1;via2" """
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import json,cv2,numpy as np,math,sys,os,yaml,rospy,tf2_ros
from sensor_msgs.msg import JointState
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
ROOT=(REPO_ROOT + ''); sys.path.insert(0,ROOT+'/swab_new/scripts'); a=sys.argv; sys.argv=['x']
from swab_common import ArmModel,CFG
sys.argv=a; A=ArmModel(); FB=-0.132; FR=ROOT+'/swab_day2/2026-12-01/frames/'; JN=CFG['joint_names']
CP=np.array([0.35,0.145,FB+0.853]); CR=(Rot.from_euler('xyz',np.radians([-0.64,5.16,-0.03]))*Rot.from_euler('xyz',[-np.pi/2,0,-np.pi/2])).as_matrix()
QT=np.array(yaml.safe_load(open(ROOT+'/husky_arm/poses/travel_pose.yaml'))['positions_rad'])
rospy.init_node('chk_calib',anonymous=True); b=tf2_ros.Buffer(); tf2_ros.TransformListener(b); rospy.sleep(1.0)
t=b.lookup_transform('map','base_link',rospy.Time(0),rospy.Duration(3)).transform; qq=t.rotation; x1,y1=t.translation.x,t.translation.y; t1=math.atan2(2*(qq.w*qq.z+qq.x*qq.y),1-2*(qq.y*qq.y+qq.z*qq.z))
m=rospy.wait_for_message('/ur/joint_states',JointState,3); d=dict(zip(m.name,m.position)); q0=np.array([d[n] for n in JN])
CF=os.environ.get('CALIB_FRAME','f387'); f=json.load(open(FR+CF+'.json')); K=np.array(f['K']).reshape(3,3); D=cv2.imread(FR+CF+'_depth.png',-1)[::2,::2].astype(float)*0.001
vv,uu=np.mgrid[0:480:2,0:640:2]; mm=(D>0.15)&(D<3)&(vv>=8)&(vv<472)&(uu>=8)&(uu<632); z=D[mm]
B=np.stack([(uu[mm]-K[0,2])*z/K[0,0],(vv[mm]-K[1,2])*z/K[1,1],z],1)@CR.T+CP; x0,y0,t0=f['base_pose_map']
_F=A.fk_all(QT); _p=[M[:3,3] for M in _F]; _self=np.array([a_+tt*(b_-a_) for a_,b_ in zip(_p[1:-1],_p[2:]) for tt in np.linspace(0,1,12)])
B=B[cKDTree(_self).query(B)[0]>0.10]                                  # drop the robot's own arm/swab seen in the travel-pose frame
X=x0+math.cos(t0)*B[:,0]-math.sin(t0)*B[:,1]; Y=y0+math.sin(t0)*B[:,0]+math.cos(t0)*B[:,1]; dx,dy=X-x1,Y-y1
C=np.c_[dx*math.cos(t1)+dy*math.sin(t1),-dx*math.sin(t1)+dy*math.cos(t1),B[:,2]]; C=C[C[:,2]>FB+0.03]
nb=cKDTree(C).query_ball_point(C,0.03,return_length=True); C=C[nb>=5]; T=cKDTree(C)
def pts(q):
    F=A.fk_all(np.array(q)); p=[M[:3,3] for M in F]; return np.array([a_+tt*(b_-a_) for a_,b_ in zip(p[1:-1],p[2:]) for tt in np.linspace(0,1,10)])
vias=[q0+np.radians([float(v) for v in s.split(',')]) for s in (sys.argv[1] if len(sys.argv)>1 else '').split(';') if s.strip()]
W=[q0]+vias+[QT]; out=[]
for i,(qa,qb) in enumerate(zip(W[:-1],W[1:])):
    w=9
    for s in np.linspace(0,1,30): w=min(w,T.query(pts(qa+s*(qb-qa)))[0].min())
    out.append(round(float(w),3))
print('base pose now (%.3f, %.3f, %.1f deg); calibrated-view clearance per segment:'%(x1,y1,math.degrees(t1)),out)
