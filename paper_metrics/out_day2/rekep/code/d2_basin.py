def stage1_subgoal_constraint1(end_effector, keypoints):
    """Bring the swab tip onto the basin floor at keypoint 8 (open floor area just beyond the rim),
    pressing slightly (~1 cm) below the floor surface to make firm contact."""
    target = keypoints[8].copy()
    target[2] -= 0.01  # slight downward press into the floor
    cost = np.linalg.norm(end_effector - target) - 0.02
    return cost
