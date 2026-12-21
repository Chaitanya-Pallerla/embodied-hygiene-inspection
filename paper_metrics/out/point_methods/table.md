# Offline target selection: map-only vs PIVOT vs MOKA vs ours, 4 recorded scenes

Scripts: `paper_metrics/pivot_step.py`, `moka_step.py`, `eval_point_methods.py`. Same image, same instruction, same depth and camera pose for every method.
VLM for PIVOT and MOKA: fresh Claude subagent per query (image + instruction only; no access to the scene history or ground truth).
PIVOT: 10 candidates, top 3, 3 iterations (12 VLM calls total per method, 3 per scene). MOKA: Grounding-DINO tiny + SAM ViT-B (CPU), 10 keypoints on the mask, 1 VLM call per scene.
Markers in `<scene>.jpg`: red X map-only, blue X uncorrected estimate, magenta square PIVOT, orange triangle MOKA, yellow circle ours, green diamond swab tip at contact.

| Scene | Map-only | PIVOT | MOKA | Ours |
|---|---|---|---|---|
| Spot 3 table leg | robot's own tool (220 mm xy) | leg, 9 cm higher (19 mm xy) | leg (17 mm) | leg (10 mm) |
| Spot 1 trench drain | bare floor (80 mm) | grate bars (84 mm*) | grate bars (76 mm*) | drain frame (5 mm) |
| Table top | top (no depth) | top, inside the edge (depth ok) | top near the edge (**no depth**: specular) | rolled rim → executed miss |
| Deboning cone | no map entry | **off the cone** (plate area, no depth) | cone (42 mm) | cone (39 mm) |
| On the intended object | 1 / 3 | 3 / 4 | 4 / 4 | 4 / 4 |
| Usable 3D target (depth at pixel) | 1 / 3 | 3 / 4 | 3 / 4 | 4 / 4 |
| VLM calls per scene | 0 | 3 | 1 (+ 2 vision models) | 1 |

\* Distance to contact is measured to where *our* swab touched; on spot 1 PIVOT and MOKA chose the grate bars, which is also a valid drain target. Compare methods by "on the intended object", and use distance only against executed contacts.

Findings
- PIVOT's random sampling never put a candidate on the small cone in three rounds (the VLM said so each round), so it converged off the object.
- MOKA's segmentation made it robust on small objects; its table-top pick has no depth (shiny steel), so it gives no 3D target without a fallback.
- PIVOT and MOKA both chose table-top points farther inside the edge than ours; ours (on the rim) is the only one that was executed and it missed.
- "On the intended object" was judged visually by Claude; needs independent human annotation. n = 4, qualitative.
