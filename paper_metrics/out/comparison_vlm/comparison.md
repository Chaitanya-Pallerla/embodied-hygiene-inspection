| Method | On object | Usable 3D target | Dist. to our contact, median (mm) | VLM calls / scene | VLM time / scene (s) | Extra tokens / scene | Vision models (CPU s / scene) |
|---|---|---|---|---|---|---|---|
| Map-only | 1/3 | 0/3 | 203.15 | 0 | 0 | 0 | none (0.0) |
| PIVOT | 3/4 | 3/4 | 87.4 | 3 | 12.51 | 1371 | none (0.0) |
| MOKA | 4/4 | 3/4 | 42.5 | 1 | 3.53 | 394 | grounding_dino_tiny, sam_vit_b_box (14.8) |
| VoxPoser (OWL-ViT, as published) | 1/4 | 1/4 | n/a | 1 | 2.86 | 618 | owlvit_b32, sam_vit_b_box (7.34) |
| VoxPoser (Grounding-DINO) | 2/4 | 2/4 | 47.7 | 1 | 2.86 | 618 | grounding_dino_tiny, sam_vit_b_box (14.8) |
| ReKep | 4/4 | 4/4 | 64.8 | 1 | 5.13 | 1038 | sam_vit_b_automask, dinov2_small (66.37) |
| Ours (Claude, VLM correction) | 4/4 | 4/4 | 10.2 | 1 | not logged | not logged | none (0.0) |
