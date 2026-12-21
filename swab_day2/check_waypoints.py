#!/usr/bin/env python3
"""Check waypoints against the move_base GLOBAL costmap before sending them (2026-12-01 lesson: an unplannable goal made
move_base wander). For each waypoint: max cost under a 0.45 m-radius disc around it, cost at the centre, unknown cells.
  check_waypoints.py route.yaml"""
import sys,yaml,math,numpy as np,rospy
from nav_msgs.msg import OccupancyGrid
rospy.init_node('check_wps',anonymous=True)
g=rospy.wait_for_message('/move_base/global_costmap/costmap',OccupancyGrid,10); r=g.info.resolution; ox,oy=g.info.origin.position.x,g.info.origin.position.y
M=np.array(g.data,dtype=np.int16).reshape(g.info.height,g.info.width); ok=True
for w in yaml.safe_load(open(sys.argv[1]))['waypoints']:
    i,j=int((w['y']-oy)/r),int((w['x']-ox)/r); R=int(0.45/r)
    if not (0<=i<M.shape[0] and 0<=j<M.shape[1]): print('wp',w['id'],'OUTSIDE the costmap'); ok=False; continue
    yy,xx=np.mgrid[-R:R+1,-R:R+1]; disc=(xx**2+yy**2)<=R*R; sub=M[max(0,i-R):i+R+1,max(0,j-R):j+R+1]; d=disc[:sub.shape[0],:sub.shape[1]]
    c=int(M[i,j]); mx=int(sub[d].max()); unk=int((sub[d]<0).sum())
    good=c>=0 and c<50 and mx<99 and unk==0; ok&=good
    print('wp',w['id'],(w['x'],w['y']),'centre cost',c,'| max cost in 0.45 m disc',mx,'| unknown cells',unk,'->','OK' if good else 'NOT OK')
print('ALL OK' if ok else 'DO NOT SEND')
