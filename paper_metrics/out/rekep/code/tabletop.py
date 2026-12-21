def stage1_subgoal_constraint1(end_effector, keypoints):
    """The swab tip touches the top surface of the stainless steel table, near the middle of the visible tabletop (between keypoints 0 and 1). It aims 5 mm below the surface so the swab is pressed into it."""
    top_surface = keypoints[[0, 1, 3, 4]]
    target = np.mean(keypoints[[0, 1]], axis=0)
    target[2] = np.mean(top_surface[:, 2]) - 0.005
    cost = np.linalg.norm(end_effector - target) - 0.01
    return cost
