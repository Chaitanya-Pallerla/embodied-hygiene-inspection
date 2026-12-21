"""Shared colour groups for paper figures and the web viewer.

The 29 VLM categories are folded into 5 coloured groups + 3 neutrals so the colours stay distinguishable
(also for colour-blind readers); hues follow a fixed, validated categorical order (blue, orange, aqua, yellow, magenta).
"""
# (name, light-background hex, dark-background hex, categories)
GROUPS = [
    ('Drains & wet floor',          '#2a78d6', '#3987e5', ['floor_drain', 'floor_wet_area']),
    ('Shackle lines & carousel',    '#eb6834', '#d95926', ['shackle_line', 'shackle_carousel']),
    ('Equipment frames & housings', '#1baf7a', '#199e70', ['equipment_frame', 'equipment_housing', 'ice_machine', 'fan_air_mover',
                                                           'electrical_box', 'step_platform']),
    ('Bins, carts & totes',         '#eda100', '#c98500', ['product_bin', 'cart', 'tote', 'container_stack', 'waste_container']),
    ('Food-contact equipment',      '#e87ba4', '#d55181', ['evisceration_trough', 'stainless_table', 'handwash_sink', 'utensil',
                                                           'cleaning_tool', 'hose', 'ppe']),
    ('Floor',                       '#d6cfc4', '#5b554d', ['floor']),
    ('Walls, pipes & overhead',     '#7d838b', '#8d939b', ['wall', 'door', 'pipe', 'overhead_structure', 'merged_structure']),
    ('Unlabelled',                  '#b4b7bb', '#3c4047', ['unknown']),
]
REACH = '#008300'      # reachable candidate (status: good) - always paired with a filled-circle marker
NOREACH = '#d03b3b'    # not reachable (status: critical) - always paired with an x marker
SELECT = '#111111'     # selected swab spot: numbered white disc with black ring


def group_of(cat):
    for i, (_, _, _, cs) in enumerate(GROUPS):
        if cat in cs: return i
    return len(GROUPS) - 1


def hex2rgb(h):
    h = h.lstrip('#'); return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
