def stage1_subgoal_constraint1(end_effector, keypoints):
    """The swab tip touches the rubber picker finger at keypoint 9 inside the drum (within 1 cm)."""
    finger_tip = keypoints[9]
    cost = np.linalg.norm(end_effector - finger_tip) - 0.01
    return cost
