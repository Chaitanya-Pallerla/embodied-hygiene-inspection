def stage1_subgoal_constraint1(end_effector, keypoints):
    """The swab tip touches the stainless steel table top: it sits at the surface height,
    pressed slightly into it, at a point on the open top surface between keypoints 15 and 16."""
    surface_pt = (keypoints[15] + keypoints[16]) / 2.0
    target = surface_pt.copy()
    target[2] = surface_pt[2] - 0.005  # press 5 mm into the surface
    cost = np.linalg.norm(end_effector - target) - 0.02
    return cost
