affordance_map = get_empty_affordance_map()
shackle = parse_query_obj('hanging overhead shackle')
(min_x, min_y, min_z), (max_x, max_y, max_z) = shackle.aabb
center_x, center_y, center_z = shackle.position
x = center_x
y = center_y
z = min_z
affordance_map = set_voxel_by_radius(affordance_map, np.array([x, y, z]), radius_cm=1, value=1)
ret_val = affordance_map
