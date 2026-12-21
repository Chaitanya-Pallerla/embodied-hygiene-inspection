# 2026-12-01 cost summary (ours: Claude as VLM/VLA via fresh subagents)

Calibration call (read one image, reply OK): 3140 ms, 31372 tokens - subtracted below, same method as the PIVOT/MOKA/VoxPoser/ReKep comparison.

| Stage | Calls | Wall time per call (s) | Extra time per call (s) | Total tokens per call | Extra tokens per call | Output tokens? |
|---|---|---|---|---|---|---|
| select | 16 | 9.7 (median 7.2) | 4.0 | 32461 | 742 | see vlm_calls.csv |
| correct | 7 | 10.7 (median 9.3) | 6.2 | 32685 | 991 | see vlm_calls.csv |
| verify | 8 | 9.4 (median 9.0) | 5.9 | 32834 | 1458 | see vlm_calls.csv |

## Robot step times (s)
| Step | n | median | min | max |
|---|---|---|---|---|
| back | 1 | 6.3 | 6.3 | 6.3 |
| drive | 7 | 20.5 | 3.0 | 115.0 |
| look | 6 | 33.6 | 15.3 | 47.8 |
| plan | 12 | 17.9 | 16.6 | 19.4 |
| pre | 10 | 26.9 | 20.1 | 40.1 |
| pre2 | 7 | 22.5 | 19.7 | 23.3 |
| raise | 1 | 6.3 | 6.3 | 6.3 |
| replan | 7 | 18.1 | 17.7 | 19.8 |
| retract | 8 | 45.4 | 30.1 | 58.6 |
| to | 9 | 14.3 | 1.3 | 27.5 |
| touch | 8 | 27.4 | 21.1 | 40.3 |

## Laptop load during the session (1 Hz, 10171 samples)
CPU total: median 18%, p95 50% | RAM used: median 8.5 GB, max 14.2 GB | GPU: not used by our pipeline (vision models are not needed)
