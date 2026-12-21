#!/usr/bin/env python3
"""Check (and optionally run) a joint-space path from the CURRENT arm pose through via-points to the travel pose:
robot body / floor / behind rules + clearance to live depth (current FK camera view). 2026-12-01.
  path_check.py check  "via1;via2"   (each via = 6 joint deltas in deg relative to the current pose, comma-separated; '' = direct)
  path_check.py run    "via1;via2"
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os,sys,math,numpy as np,yaml,rospy,actionlib
from sensor_msgs.msg import JointState, Image, CameraInfo
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
from trajectory_msgs.msg import JointTrajectoryPoint
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import cKDTree
ROOT=(REPO_ROOT + ''); sys.path.insert(0,ROOT+'/swab_new/scripts'); a=sys.argv; sys.argv=['x']
from swab_common import ArmModel,CFG
sys.argv=a; A=ArmModel(); JN=CFG['joint_names']; FLOOR_BL=-0.132; CLEAR=float(os.environ.get('CLEAR','0.06')); VMAX=0.25   # CLEAR below 0.06 only with operator OK
CAM_P=np.array([0.35,0.145,FLOOR_BL+0.853]); CAM_R=(Rot.from_euler('xyz',np.radians([-0.64,5.16,-0.03]))*Rot.from_euler('xyz',[-np.pi/2,0,-np.pi/2])).as_matrix()
QT=np.array(yaml.safe_load(open(ROOT+'/husky_arm/poses/travel_pose.yaml'))['positions_rad']); TC=np.eye(4); TC[:3,:3]=CAM_R; TC[:3,3]=CAM_P; CO=np.linalg.inv(A.fk_all(QT)[6])@TC
rospy.init_node('path_check',anonymous=True)
def qnow():
    m=rospy.wait_for_message('/ur/joint_states',JointState,3); d=dict(zip(m.name,m.position)); return np.array([d[n] for n in JN])
q0=qnow(); K=np.array(rospy.wait_for_message('/camera/color/camera_info',CameraInfo,5).K).reshape(3,3)
dm=rospy.wait_for_message('/camera/aligned_depth_to_color/image_raw',Image,5); D=np.frombuffer(dm.data,np.uint16).reshape(480,640)[::3,::3].astype(float)*0.001
T=A.fk_all(q0)[6]@CO; vv,uu=np.mgrid[0:480:3,0:640:3]; mm=(D>0.15)&(D<3); z=D[mm]
P=np.stack([(uu[mm]-K[0,2])*z/K[0,0],(vv[mm]-K[1,2])*z/K[1,1],z],1)@T[:3,:3].T+T[:3,3]
def pts(q):
    F=A.fk_all(q); p=[M[:3,3] for M in F]; s=[a_+t*(b_-a_) for a_,b_ in zip(p[1:-1],p[2:]) for t in np.linspace(0,1,8)]; return np.array(s+[(F[6]@CO)[:3,3]])
own=pts(q0); P=P[cKDTree(own).query(P)[0]>0.06]; tree=cKDTree(P)
vias=[q0+np.radians([float(x) for x in v.split(',')]) for v in sys.argv[2].split(';') if v.strip()] if len(sys.argv)>2 else []
wps=[q0]+vias+[QT]; prof=[]
for i,(qa,qb) in enumerate(zip(wps[:-1],wps[1:])):
    for s in np.linspace(0,1,30):
        q=qa+s*(qb-qa); c=9
        for p in pts(q):
            x,y,zz=p
            b='behind' if x<-0.10 else 'chassis' if (abs(x)<0.55 and abs(y)<0.39 and zz<0.30) else 'UR cabinet' if (-0.55<x<0.10 and abs(y)<0.35 and zz<0.48) else 'floor' if zz<FLOOR_BL+0.05 else None
            if b: print('FAIL',b,'segment',i,'s',round(s,2)); raise SystemExit(1)
            c=min(c,tree.query(p)[0])
        prof.append((i,round(s,2),round(c,3)))
w=min(prof,key=lambda t:t[2]); print('min clearance %.3f m at segment %d s %.2f'%(w[2],w[0],w[1]), '| per segment:',[min(c for j,_,c in prof if j==i) for i in range(len(wps)-1)])
ok=w[2]>=CLEAR; print('OK' if ok else 'TOO CLOSE')
if sys.argv[1]=='run' and ok:
    cl=actionlib.SimpleActionClient('/ur/ur_arm_scaled_pos_joint_traj_controller/follow_joint_trajectory',FollowJointTrajectoryAction); cl.wait_for_server(rospy.Duration(5))
    g=FollowJointTrajectoryGoal(); g.trajectory.joint_names=JN; t=0.0
    for qa,qb in zip(wps[:-1],wps[1:]):
        t+=max(3.0,float(np.abs(qb-qa).max())/VMAX); p=JointTrajectoryPoint(); p.positions=list(map(float,qb)); p.velocities=[0.0]*6; p.time_from_start=rospy.Duration(t); g.trajectory.points.append(p)
    cl.send_goal(g); cl.wait_for_result(rospy.Duration(t+20)); print('state',cl.get_state(),'| in travel' if np.abs(qnow()-QT).max()<math.radians(2) else '| NOT in travel')
