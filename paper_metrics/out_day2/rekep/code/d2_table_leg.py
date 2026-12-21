def stage1_subgoal_constraint1(end_effector, keypoints):
    """The swab tip touches the stainless steel table leg (keypoints 10 to 11, on the right side of the image), at the middle part of the leg."""
    top = keypoints[10]
    bottom = keypoints[11]
    target = top + 0.5 * (bottom - top)
    cost = np.linalg.norm(end_effector - target) - 0.02
    return cost
