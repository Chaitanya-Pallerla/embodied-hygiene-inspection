| Method | On object | Usable 3D target | Dist. to our contact, median of usable (mm) | VLM calls / scene | VLM extra time / scene (s) | Extra tokens / scene | Vision models (CPU s / scene) | Failure notes |
|---|---|---|---|---|---|---|---|---|
| PIVOT | 5/7 | 5/7 | 99.9 | 3 | 12.11 | 1229 | none (0) | shackle: pick in a depth hole |
| MOKA | 4/7 | 4/7 | 156.8 | 1 | 2.55 | 315 | grounding_dino_tiny, sam_vit_b_box (14.8) | Grounding-DINO box on the wrong object in 3/7 |
| VoxPoser (OWL-ViT, as published) | 0/7 | 0/7 | n/a | 1 | 1.95 | 582 | owlvit_b32, sam_vit_b_box (7.34) | 4 no detection, 1 query longer than the OWL-ViT 16-token text limit |
| VoxPoser (Grounding-DINO) | 1/7 | 1/7 | 241.5 | 1 | 1.95 | 582 | grounding_dino_tiny, sam_vit_b_box (14.8) | 1 too few 3D points (leg at 4.2 m) |
| ReKep | 4/7 | 4/7 | 116.9 | 1 | 5.09 | 1027 | sam_vit_b_automask, dinov2_small (66.37) | no robot-mask filter: 2/7 goals on its own swab |
| Ours (Claude, VLM correction) | 7/7 | 7/7 | 60.8 | 1 | 4.03 | 742 | none (0) |  |

**Day 1 + day 2 (11 scenes)**

| Method | On object | Usable 3D target |
|---|---|---|
| PIVOT | 8/11 | 8/11 |
| MOKA | 8/11 | 7/11 |
| VoxPoser (OWL-ViT, as published) | 1/11 | 1/11 |
| VoxPoser (Grounding-DINO) | 3/11 | 3/11 |
| ReKep | 8/11 | 8/11 |
| Ours (Claude, VLM correction) | 11/11 | 11/11 |
