#!/usr/bin/env python3
"""MOKA (Liu et al., 2024) re-implementation of the point-selection stage for swab contact on the 4 recorded scenes.

  1. open-vocabulary grounding of the target object: Grounding-DINO (tiny) box from the object name
  2. SAM (ViT-B) mask from that box
  3. candidate keypoints on the object mask: centroid + points spread around the mask, 6 px inside the boundary,
     drawn as numbered marks (mark-based visual prompting)
  4. the VLM (fresh Claude subagent, image + instruction only) picks the contact point   -> moka_step.py pick <scene> <id>
Runs in paper_metrics/venv_moka (segment) and any python (pick). Output: paper_metrics/out/moka/
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, sys, json, numpy as np, cv2

ROOT = (REPO_ROOT + ''); R = os.path.join(ROOT, 'nav_new/runs')
OUT = os.path.join(ROOT, 'paper_metrics/out/moka'); os.makedirs(OUT, exist_ok=True)
QDIR = '/tmp/swab_vlm/vlm_queries'; os.makedirs(QDIR, exist_ok=True)
SCENES = {
    'spot3': dict(img=f'{R}/2026-11-30_160508/touch_391/vla_input_raw.jpg', text='table leg.', obj='the stainless steel table leg'),
    'spot1': dict(img=f'{R}/2026-11-30_160508/touch_75/vla_wrist_raw.jpg', text='drain grate.', obj='the trench drain grate in the floor'),
    'tabletop': dict(img=f'{R}/2026-11-30_171528/touch_191/vla_wrist_raw.jpg', text='table top.', obj='the top surface of the stainless steel table'),
    'cone': dict(img=f'{R}/2026-11-30_171528/touch_900/vla_wrist_raw.jpg', text='metal cone.', obj='the stainless steel deboning cone'),
}
SP = os.path.join(OUT, 'state.json'); N_RING = 9; INSET = 6


def segment():
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor
    dev = os.environ.get('MOKA_DEVICE', 'cpu')   # 4 GB T1000 runs out of memory with SAM; CPU is fine for 4 images
    gp = AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-tiny'); gm = AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-tiny').to(dev)
    sp = SamProcessor.from_pretrained('facebook/sam-vit-base'); sm = SamModel.from_pretrained('facebook/sam-vit-base').to(dev)
    S = {}
    for k, sc in SCENES.items():
        bgr = cv2.imread(sc['img']); img = Image.fromarray(bgr[:, :, ::-1]); H, W = bgr.shape[:2]
        inp = gp(images=img, text=sc['text'], return_tensors='pt').to(dev)
        with torch.no_grad(): o = gm(**inp)
        r = gp.post_process_grounded_object_detection(o, inp.input_ids, box_threshold=0.25, text_threshold=0.25, target_sizes=[(H, W)])[0]
        if len(r['scores']) == 0:
            S[k] = dict(obj=sc['obj'], text=sc['text'], grounding='no detection'); print(k, 'no detection'); continue
        i = int(r['scores'].argmax()); box = [float(v) for v in r['boxes'][i]]
        si = sp(img, input_boxes=[[box]], return_tensors='pt').to(dev)
        with torch.no_grad(): so = sm(**si)
        masks = sp.image_processor.post_process_masks(so.pred_masks.cpu(), si['original_sizes'].cpu(), si['reshaped_input_sizes'].cpu())[0][0]
        best = int(so.iou_scores[0, 0].argmax()); m = masks[best].numpy().astype(np.uint8)
        cv2.imwrite(os.path.join(OUT, f'{k}_mask.png'), m * 255)
        # candidate keypoints: centroid + N_RING points on the inset boundary, evenly spaced by arc length
        inner = cv2.erode(m, np.ones((2 * INSET + 1, 2 * INSET + 1), np.uint8)); inner = inner if inner.sum() > 50 else m
        cs, _ = cv2.findContours(inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        ring = [c[np.searchsorted(seg, s)] for s in np.linspace(0, seg[-1], N_RING, endpoint=False)]
        ys, xs = np.nonzero(inner); cen = np.array([xs.mean(), ys.mean()])
        if not inner[int(cen[1]), int(cen[0])]:                      # centroid outside a non-convex mask -> nearest mask pixel
            j = np.argmin((xs - cen[0]) ** 2 + (ys - cen[1]) ** 2); cen = np.array([xs[j], ys[j]], float)
        cands = [cen.tolist()] + [p.tolist() for p in ring]
        vis = bgr.copy(); ov = vis.copy(); ov[m > 0] = (0.5 * ov[m > 0] + np.array([0, 90, 0])).astype(np.uint8); vis = ov
        cv2.rectangle(vis, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 200, 0), 2)
        cv2.imwrite(os.path.join(OUT, f'{k}_segmentation.jpg'), vis)
        q = bgr.copy()
        for n, (u, v) in enumerate(cands):
            u, v = int(u), int(v); t = f'P{n + 1}'
            cv2.circle(q, (u, v), 5, (0, 0, 255), -1); cv2.circle(q, (u, v), 5, (255, 255, 255), 1)
            (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1); x0, y0 = u + 7, v - 7
            cv2.rectangle(q, (x0 - 2, y0 - th - 2), (x0 + tw + 2, y0 + 3), (255, 255, 255), -1)
            cv2.putText(q, t, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        qp = os.path.join(QDIR, f'moka_{k}.png'); cv2.imwrite(qp, q)
        S[k] = dict(obj=sc['obj'], text=sc['text'], box=box, box_score=float(r['scores'][i]), label=r['labels'][i] if 'labels' in r else None,
                    sam_iou=float(so.iou_scores[0, 0, best]), mask_px=int(m.sum()), cands=cands, query=qp)
        print(k, 'box', np.round(box, 1), 'score', round(float(r['scores'][i]), 3), 'mask px', int(m.sum()), '->', qp)
    json.dump(S, open(SP, 'w'), indent=1)


if sys.argv[1] == 'segment':
    segment()
elif sys.argv[1] == 'pick':
    S = json.load(open(SP)); k = sys.argv[2]; i = int(sys.argv[3].lstrip('Pp'))
    S[k]['pick'] = i; S[k]['final_pixel'] = S[k]['cands'][i - 1]; json.dump(S, open(SP, 'w'), indent=1); print(k, 'P%d' % i, S[k]['final_pixel'])
