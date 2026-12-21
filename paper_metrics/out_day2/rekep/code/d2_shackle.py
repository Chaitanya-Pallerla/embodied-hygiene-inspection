def stage1_subgoal_constraint1(end_effector, keypoints):
    """Swab tip must touch the shackle stem surface (keypoint 1), within 1 cm."""
    target = keypoints[1]
    cost = np.linalg.norm(end_effector - target) - 0.01
    return cost
