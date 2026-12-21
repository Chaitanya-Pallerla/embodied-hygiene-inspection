#!/usr/bin/env python3
"""Per-image inference time of the vision models used by the baselines (CPU, laptop i-series; model loading excluded).
Runs in paper_metrics/venv_moka. Output: paper_metrics/out/cost/perception_timing.json"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, json, time, numpy as np, cv2, torch
from PIL import Image
from transformers import (AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor, OwlViTProcessor,
                          OwlViTForObjectDetection, AutoImageProcessor, AutoModel, pipeline)
PM = (REPO_ROOT + '/paper_metrics/out'); SC = json.load(open(f'{PM}/scenes.json'))
imgs = [Image.fromarray(cv2.imread(s['img'])[:, :, ::-1]) for s in SC.values()]; REP = 2
gp = AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-tiny'); gm = AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-tiny')
sp = SamProcessor.from_pretrained('facebook/sam-vit-base'); sm = SamModel.from_pretrained('facebook/sam-vit-base')
op = OwlViTProcessor.from_pretrained('google/owlvit-base-patch32'); om = OwlViTForObjectDetection.from_pretrained('google/owlvit-base-patch32')
dp = AutoImageProcessor.from_pretrained('facebook/dinov2-small'); dm = AutoModel.from_pretrained('facebook/dinov2-small')
gen = pipeline('mask-generation', model='facebook/sam-vit-base', device=-1)


def t(fn, rep=REP):
    out = []
    for im in imgs:
        for _ in range(rep):
            t0 = time.perf_counter(); fn(im); out.append(time.perf_counter() - t0)
    return dict(mean_s=round(float(np.mean(out)), 3), std_s=round(float(np.std(out)), 3), n=len(out))


@torch.no_grad()
def gd(im): gm(**gp(images=im, text='object.', return_tensors='pt'))
@torch.no_grad()
def sam_box(im): sm(**sp(im, input_boxes=[[[100, 100, 300, 300]]], return_tensors='pt'))
@torch.no_grad()
def owl(im): om(**op(text=[['a photo of an object']], images=im, return_tensors='pt'))
@torch.no_grad()
def dino(im): dm(**dp(images=im.resize((448, 336)), return_tensors='pt', do_resize=False, do_center_crop=False))
def automask(im): gen(im, points_per_batch=64)


R = dict(device='cpu', torch_threads=torch.get_num_threads(), note='GPU (Quadro T1000, 4 GB) ran out of memory with SAM-B + Grounding-DINO, so all baselines ran on CPU',
         grounding_dino_tiny=t(gd), sam_vit_b_box=t(sam_box), owlvit_b32=t(owl), dinov2_small=t(dino), sam_vit_b_automask=t(automask, 1))
json.dump(R, open(f'{PM}/cost/perception_timing.json', 'w'), indent=1); print(json.dumps(R, indent=1))
