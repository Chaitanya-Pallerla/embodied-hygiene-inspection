affordance_map = get_empty_affordance_map()
basin = parse_query_obj('stainless steel carousel basin')
(min_x, min_y, min_z), (max_x, max_y, max_z) = basin.aabb
center_x, center_y, center_z = basin.position
x = int(center_x)
y = int(center_y)
# find the lowest occupied voxel of the basin at its centre column (the floor surface)
column = np.where(basin.occupancy_map[x, y, :])[0]
if len(column) > 0:
    z = int(column.max()) if column.max() < max_z else int(column.min())
else:
    z = int(min_z)
affordance_map[x, y, z] = 1
ret_val = affordance_map
