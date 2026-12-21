def stage1_subgoal_constraint1(end_effector, keypoints):
    """The swab tip (end-effector) touches the table leg at its mid-height surface point (keypoint 2)."""
    cost = np.linalg.norm(end_effector - keypoints[2]) - 0.02
    return cost
