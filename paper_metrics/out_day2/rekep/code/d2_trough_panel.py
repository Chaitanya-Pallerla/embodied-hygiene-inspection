def stage1_subgoal_constraint1(end_effector, keypoints):
    """The swab tip touches the centre of the stainless steel front panel (keypoint 17), staying within 2 cm of it."""
    target = keypoints[17]
    cost = np.linalg.norm(end_effector - target) - 0.02
    return cost
