# DAY-2 COPY (2026-12-01 scenes from out_day2/scenes.json); the original script is unchanged.
#!/usr/bin/env python3
"""VoxPoser (Huang et al., 2023) re-implementation of the target (affordance) stage for swab contact on the 4 recorded scenes.

The LLM sees no image: it writes Python against VoxPoser's perception API (parse_query_obj / get_empty_affordance_map),
in VoxPoser's voxel coordinates. Perception = OWL-ViT (open-vocabulary detection) + SAM mask + recorded depth -> 3D voxels
in the robot frame (x forward, y left, z up). The goal is the affordance maximum after VoxPoser's smoothing
(Euclidean distance transform), as its planner uses it. Single-step task, so the composer/planner LMP layers are not needed.

  voxposer_step.py prompt <scene>               print the LMP prompt for the LLM
  voxposer_step.py run <scene> <code.py>        execute the LLM's code (numpy only, checked) and record the 3D goal
Runs in paper_metrics/venv_moka. Output: paper_metrics/out/voxposer/
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # repository root
import os, sys, json, re, numpy as np

ROOT = (REPO_ROOT + ''); PM = os.path.join(ROOT, 'paper_metrics/out_day2')
OUT = os.path.join(PM, 'voxposer'); os.makedirs(OUT, exist_ok=True)
SC = json.load(open(os.path.join(PM, 'scenes.json')))
BOUNDS = np.array([[0.15, 1.65], [-0.95, 0.65], [-0.20, 1.50]])      # workspace in base_link (m)
WIDE = {'d2_table_leg': np.array([[0.15, 5.15], [-2.75, 0.65], [-0.20, 1.50]])}   # target 4.5 m away: workspace widened for this scene only
_sc = sys.argv[2] if len(sys.argv) > 2 else None
BOUNDS = WIDE.get(_sc, BOUNDS)
N = 100; RES = (BOUNDS[:, 1] - BOUNDS[:, 0]) / N

PROMPT = '''You are writing Python code for a robot (VoxPoser-style language model program). The robot is a UR5e arm on a mobile base,
holding a swab. You have these APIs (all coordinates are integer voxel indices in a {n}x{n}x{n} grid; x points forward from the
robot, y to the robot's left, z up; one voxel is about {r:.1f} cm):
  parse_query_obj(name: str) -> Object   # open-vocabulary 3D detection of an object or part by name
      Object.position   -> np.array([x, y, z])  voxel centre of the object
      Object.aabb       -> (np.array([min_x, min_y, min_z]), np.array([max_x, max_y, max_z]))
      Object.occupancy_map -> bool array ({n},{n},{n}), True on the object's voxels
  get_empty_affordance_map() -> float array ({n},{n},{n}) of zeros
  set_voxel_by_radius(voxel_map, voxel_xyz, radius_cm, value) -> voxel_map
numpy is available as np. Write the code for this query and assign the final map to `ret_val`.

Example
# Query: a point on the top of the table.
affordance_map = get_empty_affordance_map()
table = parse_query_obj('table')
(min_x, min_y, min_z), (max_x, max_y, max_z) = table.aabb
center_x, center_y, center_z = table.position
x = center_x
y = center_y
z = max_z
affordance_map[x, y, z] = 1
ret_val = affordance_map

Example
# Query: a point at the center of the drawer handle.
affordance_map = get_empty_affordance_map()
handle = parse_query_obj('drawer handle')
affordance_map = set_voxel_by_radius(affordance_map, handle.position, radius_cm=1, value=1)
ret_val = affordance_map

# Query: the point on {obj} where the swab should touch.
'''


class Obj:
    def __init__(self, pts):
        v = np.clip(((pts - BOUNDS[:, 0]) / RES).astype(int), 0, N - 1)
        self.occupancy_map = np.zeros((N, N, N), bool); self.occupancy_map[v[:, 0], v[:, 1], v[:, 2]] = True
        idx = np.argwhere(self.occupancy_map); self.position = np.round(idx.mean(axis=0)).astype(int)
        self.aabb = (idx.min(axis=0), idx.max(axis=0)); self.n_points = len(pts)


def perception(scene):
    import torch, cv2
    from PIL import Image
    from transformers import OwlViTProcessor, OwlViTForObjectDetection, SamModel, SamProcessor
    s = SC[scene]; bgr = cv2.imread(s['img']); D = cv2.imread(s['depth'], -1).astype(float) / 1000.0; H, W = D.shape
    img = Image.fromarray(bgr[:, :, ::-1]); K = np.array(s['K']); Rc, Pc = np.array(s['cam_R']), np.array(s['cam_P'])
    DET = os.environ.get('VOXPOSER_DET', 'owlvit')      # owlvit = faithful; gdino = perception swapped for Grounding-DINO (as in MOKA)
    if DET == 'gdino':
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        gp = AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-tiny'); gm = AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-tiny')
    else:
        op = OwlViTProcessor.from_pretrained('google/owlvit-base-patch32'); om = OwlViTForObjectDetection.from_pretrained('google/owlvit-base-patch32')
    sp = SamProcessor.from_pretrained('facebook/sam-vit-base'); sm = SamModel.from_pretrained('facebook/sam-vit-base')
    log = []

    def parse_query_obj(name):
        if DET == 'gdino':
            inp = gp(images=img, text=name.lower().strip('.') + '.', return_tensors='pt')
            with torch.no_grad(): o = gm(**inp)
            r = gp.post_process_grounded_object_detection(o, inp.input_ids, box_threshold=0.25, text_threshold=0.25, target_sizes=[(H, W)])[0]
        else:
            inp = op(text=[[f'a photo of a {name}']], images=img, return_tensors='pt')
            with torch.no_grad(): o = om(**inp)
            r = op.post_process_object_detection(o, threshold=0.05, target_sizes=torch.tensor([[H, W]]))[0]
        if len(r['scores']) == 0: log.append(dict(query=name, detection=None)); raise RuntimeError(f'no detection for {name!r}')
        i = int(r['scores'].argmax()); box = [float(v) for v in r['boxes'][i]]
        si = sp(img, input_boxes=[[box]], return_tensors='pt')
        with torch.no_grad(): so = sm(**si)
        mk = sp.image_processor.post_process_masks(so.pred_masks, si['original_sizes'], si['reshaped_input_sizes'])[0][0]
        m = mk[int(so.iou_scores[0, 0].argmax())].numpy() & (D > 0.1)
        vs, us = np.nonzero(m); z = D[vs, us]; ray = np.linalg.inv(K) @ np.vstack([us, vs, np.ones_like(us)])
        pts = (Pc[:, None] + Rc @ (ray * z)).T
        ok = np.all((pts >= BOUNDS[:, 0]) & (pts < BOUNDS[:, 1]), axis=1); pts = pts[ok]
        log.append(dict(query=name, box=box, score=float(r['scores'][i]), mask_px=int(m.sum()), points=int(len(pts))))
        cv2.imwrite(os.path.join(OUT, f'{scene}_{DET}_{re.sub("[^a-z0-9]+", "_", name.lower())}_mask.png'), m.astype(np.uint8) * 255)
        if len(pts) < 20: raise RuntimeError(f'too few 3D points for {name!r}')
        return Obj(pts)
    # scene surface points (for the surface check)
    vs, us = np.nonzero(D > 0.1); ray = np.linalg.inv(K) @ np.vstack([us, vs, np.ones_like(us)])
    cloud = (Pc[:, None] + Rc @ (ray * D[vs, us])).T
    return parse_query_obj, log, cloud


def get_empty_affordance_map(): return np.zeros((N, N, N))


def set_voxel_by_radius(vm, xyz, radius_cm, value):
    xyz = np.asarray(xyz, int); r = max(int(np.ceil(radius_cm / 100.0 / RES.min())), 0)
    g = np.indices((2 * r + 1,) * 3).reshape(3, -1).T - r; g = g[np.linalg.norm(g * RES, axis=1) <= radius_cm / 100.0 + 1e-9] + xyz
    g = g[np.all((g >= 0) & (g < N), axis=1)]; vm[g[:, 0], g[:, 1], g[:, 2]] = value; return vm


BANNED = re.compile(r'\b(import|open|exec|eval|__|os\.|sys\.|subprocess|compile|globals|locals|getattr|setattr)\b')
if sys.argv[1] == 'prompt':
    print(PROMPT.format(n=N, r=RES.mean() * 100, obj=SC[sys.argv[2]]['obj']))
elif sys.argv[1] == 'run':
    scene = sys.argv[2]; code = open(sys.argv[3]).read()
    if BANNED.search(code): sys.exit('refused: generated code uses a disallowed construct')
    parse_query_obj, log, cloud = perception(scene)
    env = dict(np=np, parse_query_obj=parse_query_obj, get_empty_affordance_map=get_empty_affordance_map, set_voxel_by_radius=set_voxel_by_radius)
    rec = dict(scene=scene, code=code)
    try:
        exec(compile(code, 'lmp', 'exec'), env); A = np.asarray(env['ret_val'], float)
        if A.max() <= 0: raise RuntimeError('empty affordance map')
        # goal = affordance maximum (VoxPoser's planner target); ties -> the maximum voxel nearest the maxima's centroid
        top = np.argwhere(A >= A.max() - 1e-9); g = top[np.argmin(np.linalg.norm(top - top.mean(axis=0), axis=1))]
        goal = BOUNDS[:, 0] + (g + 0.5) * RES
        dsurf = float(np.min(np.linalg.norm(cloud - goal, axis=1)))
        rec.update(goal_voxel=g.tolist(), goal_bl=np.round(goal, 3).tolist(), dist_to_nearest_surface_mm=round(dsurf * 1000, 1), n_affordance_voxels=int((A > 0).sum()))
    except Exception as e:
        rec.update(error=str(e))
    rec['perception'] = log
    SPATH = os.path.join(OUT, f"state_{os.environ.get('VOXPOSER_DET', 'owlvit')}.json")
    S = json.load(open(SPATH)) if os.path.exists(SPATH) else {}
    S[scene] = rec; json.dump(S, open(SPATH, 'w'), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != 'code'}))
