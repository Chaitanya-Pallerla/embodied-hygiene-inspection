# 2026-12-01 swab session summary (written 11:33, battery low)

## Spots
- 1001 black utility cart deck: skipped - operator: skip the cart deck, pick a table leg instead
- 1002 stainless table leg, right-side row: contact_on_target (table leg, 11.7 N)
- 1003 overhead shackle, right line: skipped - not reachable: hangs against the wall above the trough row; depth at the pick is the wall; operator chose the left line instead
- 1004 overhead shackle, left line: not touched
- 1005 stainless trough interior (basin): not touched
- 1006 stainless trough front panel between the rails (evisceration line): unclear / light sliding (trough panel, 3.7 N max)
- 1007 overhead shackle prong, left (operator-directed target, current position): contact_on_target (shackle prong, free-hanging, 3.7 N)
- 1008 defeathering drum (Yardbird), outside wall between finger mounts: contact_off_target (drum outside: foam on a finger mount, 5.1 N)
- 1009 defeathering drum, outside, plain band below the label (retry): contact_on_target (drum outside, bare steel, 20 N)

## Claude calls (fresh subagents, transcript-measured)
- 19 calls incl. calibration; per stage: calibration: 1, select: 8, correct: 5, verify: 5

## Pending
- 1010: INSIDE of the Yardbird drum - operator moved the robot closer; look-in view f334 taken (look_at.py, via wrist_1 -40); Claude picked an upright picker-finger tip (f334 390 178, h 0.63 m). NOT touched: inside view showed an unexplained surface 0.36-0.43 m from the camera on the right (h ~0.94, rim is 0.82-0.85) and the 60 deg plan passed through it; vertical/75 deg plans failed the live check by 1 mm. Next: a 2nd look-in view from another angle to resolve it, then plan the touch. Return to travel needed the operator to reverse ~0.4 m (travel-pose swab tip was within mm-cm of the rim).
- Battery 22.6 V at ~11:50.

## Files
- swab_day2/2026-12-01/: frames/, spots.json, vlm_calls.csv, steps.csv, resources.csv, bundles/<id>/ (ground_truth.json + tasks.md), routes/
- nav_new/runs/2026-12-01_095311/: eval.bag(.active), teleop.bag, events.csv, touch_<id>/ (arm logs, images, wrench)
- husky_side_copy_2026-12-01/: Husky /tmp logs (driver, ros launch, node logs)

## Afternoon (after battery swap, run nav_new/runs/2026-12-01_120302)
- Camera USB needed a re-plug; nav stack now started with nav_new/start_nav_noreset.sh (copy, initial_reset=false). 4 failed starts kept as runs/*_camera_failed.
- 1010/1011/1012: inside-drum picks from look-down views; NOT touched. Look-down FK camera pose is off by ~10-15 cm / ~10-15 deg (rim at 0.80 m appears at 0.84-0.95 m); 1011 aborted at pre-touch by the live-depth check (planned point on the rim, 9.6 cm short). Rim-based pose fits rejected (6-DoF: 46 deg; 3-DoF: 14.8 deg / 13 cm, residual 5.5 cm).
- 1013: INSIDE the drum, touched via a 20 cm stand-off pre-touch + close-range wrist correction (error ~2 cm at 8 cm range): 6.8 N stop 1.5 cm early; VLM + main session: contact_off_target = the ADJACENT picker finger tip (still a picker finger, food-contact). Tip-target 16 mm.
- Lesson: for inside / look-down targets use a large stand-off and correct from the close wrist view; a proper hand-eye calibration is needed for look-down poses.
- KEY FINDING: the wrist camera is fixed to the wrist_2 link (ArmModel.fk_all index 5), NOT the tool flange (index 6). With index 6 a flat table top came out tilted 61 deg (wrist_3 turned 102 deg); with index 5: tilt 8.8 deg, height 0.913 vs 0.90 m; drum rim level within +-0.4-0.8 cm. Remaining small correction from the table plane: -3.1/-11.1 deg, -1.6 cm (IQR 4.3 mm). arm_touch.py (main file, not edited) still uses index 6 for look_wrist/correct/live check -> camera steps done with swab_day2 tools.
- 1014: TABLE TOP (wet panel, 10.5 cm from the rolled front edge), from a look-down view: pre-touch live-depth check within 1.0 cm; operator moved the base -> point re-mapped through the map (depth within 1.4 cm, ~3-4 cm sideways drift) -> VLA correction 85 px off the weld ridge -> 11.9 N stop (8.8 N normal), contact_on_target. Tip-target 15 mm.
- 1015: CAROUSEL BASIN floor (residue, ~19 deg slope), robot parked close; look-down view (wrist_2 camera model, NO table correction - it does not transfer between poses), 20 cm stand-off check within 2.4 cm, 9.4 N stop (9.3 N normal) 1 cm early, contact_on_target.
