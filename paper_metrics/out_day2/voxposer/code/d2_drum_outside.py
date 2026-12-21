affordance_map = get_empty_affordance_map()
drum = parse_query_obj('defeathering drum')
(min_x, min_y, min_z), (max_x, max_y, max_z) = drum.aabb
center_x, center_y, center_z = drum.position
# outside wall facing the robot: the near side of the drum (smallest x), at mid height
x = int(min_x)
y = int(center_y)
z = int((min_z + max_z) // 2)
affordance_map = set_voxel_by_radius(affordance_map, np.array([x, y, z]), radius_cm=1, value=1)
ret_val = affordance_map
