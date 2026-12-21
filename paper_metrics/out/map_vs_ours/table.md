# Offline: map-only vs uncorrected estimate vs ours (Claude VLA), 4 real scenes

Script: `paper_metrics/offline_map_vs_ours.py` (inputs read-only). Images: `spot3.jpg spot1.jpg tabletop.jpg cone.jpg`
Markers: red X = map-only, blue X = uncorrected target handed to the VLA step, yellow circle + red dot = ours, green diamond = swab tip at contact (FK, 23 cm tip).

| Scene | Map-only lands on | Map-only → contact (xy / 3D) | Uncorrected estimate lands on | Uncorrected → contact | Ours lands on | Ours → contact | Executed result (ours) |
|---|---|---|---|---|---|---|---|
| Spot 3 table leg | robot's own swab holder (target hidden; no depth) | 220 / 325 mm | leg (lidar estimate), depth gap 3.2 cm | 44 mm | leg | **10 mm** | force contact |
| Spot 1 trench drain | bare floor beside the grate (depth says "surface present") | 80 / 82 mm | same as map-only | 82 mm | drain frame | **5 mm** | force contact |
| Table top | table top (no depth: specular steel; reach not checked) | no contact | floor, 1.18 m behind expected | no contact | rolled rim | no contact | **miss** |
| Deboning cone | no map entry (operator-added) | n/a | background cart, 1.37 m behind expected | 116 / 130 mm | cone body | **37 / 39 mm** (includes 4 cm overshoot) | light contact |

Notes for the paper
- Depth check is meaningful for baselines only; for ours it is circular (the 3D target is built from that pixel's depth).
- Spot 1 shows why a depth check alone is not enough: the map target sits on a real surface (the floor) that is the wrong object; only image reasoning catches it.
- The table top is an honest failure case for ours: the map point appears on the top, the VLA moved it toward the rim, and the swab slid past.
- "Lands on" was judged visually by Claude, the method under test. Needs independent human annotation before publication.
- n = 4 scenes; treat as qualitative evidence, not a rate.
