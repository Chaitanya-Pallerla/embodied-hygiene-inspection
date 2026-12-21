def stage1_subgoal_constraint1(end_effector, keypoints):
    """The swab tip touches the surface of the stainless steel deboning cone at keypoint 0 (within 1 cm)."""
    cost = np.linalg.norm(end_effector - keypoints[0]) - 0.01
    return cost
