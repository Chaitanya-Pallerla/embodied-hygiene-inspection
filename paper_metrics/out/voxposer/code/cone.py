affordance_map = get_empty_affordance_map()
cone = parse_query_obj('stainless steel deboning cone')
(min_x, min_y, min_z), (max_x, max_y, max_z) = cone.aabb
center_x, center_y, center_z = cone.position
# target the cone's outer surface facing the robot, at mid height along its centre line
y = int(center_y)
z = int((min_z + max_z) // 2)
occ = cone.occupancy_map
xs = np.where(occ[:, y, z])[0]
if len(xs) > 0:
    x = int(xs.min())
else:
    x = int(min_x)
affordance_map = set_voxel_by_radius(affordance_map, np.array([x, y, z]), radius_cm=1, value=1)
ret_val = affordance_map
