affordance_map = get_empty_affordance_map()
leg = parse_query_obj('stainless steel table leg')
(min_x, min_y, min_z), (max_x, max_y, max_z) = leg.aabb
center_x, center_y, center_z = leg.position
# touch the leg's front face (the side facing the robot), at mid height
x = min_x
y = center_y
z = (min_z + max_z) // 2
affordance_map = set_voxel_by_radius(affordance_map, np.array([x, y, z]), radius_cm=1, value=1)
ret_val = affordance_map
