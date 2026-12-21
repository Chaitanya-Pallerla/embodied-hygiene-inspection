# 30 Nov map vs 1 Dec (day 2): what changed

Scripts: `paper_metrics/day2/map_change_day2.py`, `paper_metrics/day2/map_only_day2.py` (new; map and frames read-only).

## Alignment of day-2 views to the 30 Nov map (travel-pose frames, grouped by robot stop)

| Stop | Base (x, y) | Frames | Inliers <5 cm before -> after | Localization offset found | Usable |
|---|---|---|---|---|---|
| 0 | [0.42, -0.06] | 22 | 0.007 -> 0.084 | 0.352 m, -3.5 deg | no |
| 1 | [2.16, 0.28] | 24 | 0.058 -> 0.162 | 0.19 m, 3.5 deg | no |
| 2 | [5.92, -0.02] | 27 | 0.41 -> 0.61 | 0.01 m, 2.5 deg | yes |
| 3 | [11.9, 0.6] | 55 | 0.0 -> 0.205 | 1.317 m, 12.75 deg | no |
| 4 | [13.15, 0.21] | 13 | 0.424 -> 0.452 | 0.503 m, -8.5 deg | yes |
| 5 | [17.36, 1.58] | 7 | 0.324 -> 0.441 | 0.917 m, 7.0 deg | no |
| 6 | [18.74, 1.57] | 47 | 0.558 -> 0.747 | 0.126 m, 4.5 deg | yes |
| 7 | [19.4, 1.68] | 35 | 0.493 -> 0.655 | 0.231 m, 1.25 deg | yes |
| 8 | [18.89, 0.35] | 16 | 0.259 -> 0.567 | 0.104 m, -4.75 deg | yes |
| 9 | [1.93, 2.69] | 15 | 0.0 -> 0.176 | 1.039 m, -9.25 deg | no |

5 of 10 stops aligned (stop 4 only weakly: 0.45 inliers). The others look at areas the 30 Nov map barely covers (far views, the trough row at x~12 m, the carousel) or had a localization error too large to undo; no change is claimed there.

## Confirmed change

- **Defeathering drum (Yardbird) moved / added.** At stops 6 and 7 the front drum is new: its points sit on grid cells the 30 Nov map saw as free floor (`stop_06.jpg`, `stop_07.jpg`, red). The drum labelled in the 30 Nov map is ~2 m away (segment 129, centroid 21.1, 4.2 m). Contact 1009 is on free cells of the 30 Nov grid; contact 1013 is on cells the map assigns to segment 224 (Portacool cooler + end wall + curtain, merged), so in neither place does the map have a drum (`grid_30nov_vs_day2_contacts_v2.png`; corrected 1 Dec, the first version said both were on free cells).

Other "gone" hits (floor, trench grate, far walls) are grazing-angle floor and long-range depth noise, not moved objects; they are listed in `segments_changed.csv` but not claimed. New-object clusters at stop 8 (table area) were not confirmed visually.

## Map-only target on the day-2 spots (best case: nearest point of the matching labelled 30 Nov segment to the real contact)

| Spot | Target | Nearest map segment | Best-case map-only miss | Reading |
|---|---|---|---|---|
| 1002 | stainless table leg (trough row) | 172 trough support leg | 77 mm | fixed leg; map fine |
| 1006 | evisceration trough front panel | 272 trough faucet riser | 2581 mm | no labelled trough in the map there (unmapped); not a change |
| 1007 | overhead shackle | 256 shackle tips (low, ~1.1-1.5 m) | 219 mm | free-swinging shackle + localization |
| 1009 | defeathering drum, outside | 203 drum machine pedestal base | 1615 mm | **drum moved: map-only misses by 1.6 m** |
| 1013 | defeathering drum, inside finger | 203 drum machine pedestal base | 1736 mm | **drum moved: map-only misses by 1.7 m** |
| 1014 | stainless table top | 234 stainless table / stand near curtain door | 69 mm | table where the map says |
| 1015 | carousel basin floor | 306 floor under shackle carousel edge | 739 mm | carousel basin not covered by the map at that stop |

Our live pipeline touched the intended object at 5 of these 7 (1006 unclear, 1013 the neighbouring finger), including the drum at its new place (1009), because the camera saw the drum where it actually was.
