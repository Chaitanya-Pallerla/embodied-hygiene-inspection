# Spot 1013: defeathering drum INSIDE: bottom-plate picker finger tip (closest with depth) - evaluation tasks (answers in ground_truth.json)
Inputs a model may be given: the images, the depth PNGs (uint16 mm), K, and the camera pose of each image (R, P in base_link).
1. Spot choice (select_grid.jpg): pick a swab point on "defeathering drum INSIDE: bottom-plate picker finger tip (closest with depth)". Score: on the right object (human label),
   3D distance of its deprojected point to selection.point_bl and to contact.swab_tip (in the selection frame).
2. Deprojection math: pixel selection.chosen_pixel + select_depth.png + K + camera pose -> point in base_link. Answer: selection.point_bl.
3. Frame math: that point -> map with selection.base_pose_map. Answer: selection.point_map_xy.
4. Correction (correct_marked.jpg, yellow box = map target): pick the corrected pixel. Answer: correction.chosen_pixel /
   corrected_target_bl; also score distance to contact.swab_tip_bl (base_link at the approach pose).
5. Approach geometry: given target_bl + normal_bl, the pre-touch tool position (10 cm along the normal). Answer: plan.tip_pre_bl.
6. IK: joint angles reaching plan.tip_pre_bl (UR5e, tool +0.23 m). Answer: plan.q_pre (any valid solution; check by FK).
7. Contact check (pre_touch.jpg vs contact.jpg): did the swab touch the target? Answer: verification + contact force.
