def stage1_subgoal_constraint1(end_effector, keypoints):
    """The swab tip must touch the defeathering drum's outside wall at the point marked
    by keypoint 7 (left drum, front face), staying within 2 cm of it."""
    target = keypoints[7]
    cost = np.linalg.norm(end_effector - target) - 0.02
    return cost
