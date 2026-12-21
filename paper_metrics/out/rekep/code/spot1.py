def stage1_subgoal_constraint1(end_effector, keypoints):
    """Swab tip pressed onto the trench drain grate at keypoint 12, slightly below its surface for contact."""
    target = keypoints[12] + np.array([0.0, 0.0, -0.01])
    cost = np.linalg.norm(end_effector - target) - 0.02
    return cost
