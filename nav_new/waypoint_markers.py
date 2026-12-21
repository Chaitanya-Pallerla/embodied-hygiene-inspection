#!/usr/bin/env python3
"""Publishes the loop waypoints (config/waypoints_loop.yaml) as RViz markers on /loop_mission/waypoints (latched)."""
import os, math, yaml, rospy
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point

H = os.path.dirname(os.path.abspath(__file__))
W = yaml.safe_load(open(os.path.join(H, 'config', 'waypoints_loop.yaml')))['waypoints']
rospy.init_node('waypoint_markers')
pub = rospy.Publisher('/loop_mission/waypoints', MarkerArray, queue_size=1, latch=True)
ma = MarkerArray()
line = Marker(type=Marker.LINE_STRIP, ns='loop', id=0, action=Marker.ADD)
line.header.frame_id = 'map'; line.scale.x = 0.05; line.color.r, line.color.g, line.color.b, line.color.a = 0.2, 0.6, 1.0, 0.9
line.pose.orientation.w = 1
line.points = [Point(w['x'], w['y'], 0.05) for w in W] + [Point(W[0]['x'], W[0]['y'], 0.05)]
ma.markers.append(line)
for w in W:
    c = (0.9, 0.1, 0.1) if w['clearance'] < 0.5 else ((1.0, 0.6, 0.0) if w['clearance'] < 0.65 else (0.1, 0.8, 0.2))
    a = Marker(type=Marker.ARROW, ns='wp', id=w['id'], action=Marker.ADD); a.header.frame_id = 'map'
    a.pose.position.x, a.pose.position.y, a.pose.position.z = w['x'], w['y'], 0.1
    a.pose.orientation.z, a.pose.orientation.w = math.sin(w['yaw'] / 2), math.cos(w['yaw'] / 2)
    a.scale.x, a.scale.y, a.scale.z = 0.6, 0.12, 0.12; a.color.r, a.color.g, a.color.b = c; a.color.a = 1
    t = Marker(type=Marker.TEXT_VIEW_FACING, ns='label', id=w['id'], action=Marker.ADD); t.header.frame_id = 'map'
    t.pose.position.x, t.pose.position.y, t.pose.position.z = w['x'], w['y'], 0.6; t.pose.orientation.w = 1
    t.scale.z = 0.35; t.color.r = t.color.g = t.color.b = 1.0; t.color.a = 1; t.text = f"wp{w['id']}"
    ma.markers += [a, t]
pub.publish(ma); rospy.loginfo('published %d waypoints', len(W)); rospy.spin()
