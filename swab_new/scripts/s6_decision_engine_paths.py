"""A* on the traversable grid (shared by the simulator; same cost model as s6_decision_engine)."""
import os, heapq, numpy as np
from swab_common import DATA

_g = np.load(os.path.join(DATA, 'grid.npz'))
_res, _x0, _y0, _trav = float(_g['res']), float(_g['x0']), float(_g['y0']), _g['traversable']


def _cell(p): return (int((p[1] - _y0) / _res), int((p[0] - _x0) / _res))


def _nearest_trav(s):
    if _trav[s]: return s
    ys, xs = np.nonzero(_trav); k = np.argmin((ys - s[0]) ** 2 + (xs - s[1]) ** 2); return (int(ys[k]), int(xs[k]))


def astar_path(a, b):
    sa, sb = _nearest_trav(_cell(a)), _nearest_trav(_cell(b))
    H = lambda s: np.hypot(s[0] - sb[0], s[1] - sb[1])
    openq = [(H(sa), 0.0, sa)]; came = {sa: None}; cost = {sa: 0.0}
    while openq:
        _, gc, s = heapq.heappop(openq)
        if s == sb: break
        if gc > cost[s]: continue
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                t = (s[0] + dy, s[1] + dx)
                if (not dy and not dx) or not (0 <= t[0] < _trav.shape[0] and 0 <= t[1] < _trav.shape[1]) or not _trav[t]: continue
                nc = gc + np.hypot(dy, dx)
                if nc < cost.get(t, 1e18): cost[t] = nc; came[t] = s; heapq.heappush(openq, (nc + H(t), nc, t))
    if sb not in came: return None
    out = []; s = sb
    while s is not None: out.append([_x0 + (s[1] + .5) * _res, _y0 + (s[0] + .5) * _res]); s = came[s]
    out = out[::-1]
    out = [list(a)] + out[1:-1:3] + [list(b)]          # thin the cell path, keep exact endpoints
    return out
