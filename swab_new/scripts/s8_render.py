#!/usr/bin/env python3
"""Off-screen Open3D renderer used by s8_paper_figures.py (run as a separate process: Open3D 0.13 cannot open a
second hidden window in one process).

usage: s8_render.py job.json
job = {"W":2400,"H":1600,"point_size":2.5,"shared_crop":true,"pad":30,
       "views":[{"name":..,"clouds":[npz,...],"meshes":[ply,...],"lookat":[..],"front":[..],"up":[..],"zoom":..,
                 "project":[[x,y,z],...]}], "out_dir":..}
npz clouds hold P (n,3 float) and C (n,3 uint8). For every view writes <name>.png (white background, cropped) and
<name>.json with the projected pixel position of each "project" point (after crop) and whether it is occluded.
"""
import sys, json, os, numpy as np, open3d as o3d

job = json.load(open(sys.argv[1])); W, H = job.get('W', 2400), job.get('H', 1600); pad = job.get('pad', 30)
vis = o3d.visualization.Visualizer(); vis.create_window(width=W, height=H, visible=False)
ro = vis.get_render_option(); ro.background_color = np.array([1.0, 1.0, 1.0]); ro.point_size = float(job.get('point_size', 2.5))
ro.mesh_show_back_face = True; ro.light_on = True
results = []
for v in job['views']:
    vis.clear_geometries()
    for f in v.get('clouds', []):
        d = np.load(f); pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(d['P'].astype(np.float64)))
        pc.colors = o3d.utility.Vector3dVector(d['C'].astype(np.float64) / 255); vis.add_geometry(pc)
    for f in v.get('meshes', []):
        m = o3d.io.read_triangle_mesh(f); m.compute_vertex_normals(); vis.add_geometry(m)
    ctr = vis.get_view_control()
    ctr.set_lookat(v['lookat']); ctr.set_front(v['front']); ctr.set_up(v['up']); ctr.set_zoom(v['zoom'])
    if 'fov_step' in v: ctr.change_field_of_view(step=v['fov_step'])
    vis.poll_events(); vis.update_renderer()
    img = np.asarray(vis.capture_screen_float_buffer(do_render=True)); dep = np.asarray(vis.capture_depth_float_buffer(do_render=True))
    # label anchors: Open3D 0.13's pinhole export does not match the rendered vertical axis, so draw each anchor as a
    # uniquely coloured unlit sphere in a second pass (same camera) and read back its pixel centroid
    proj = []
    if v.get('project'):
        vis.clear_geometries(); cols = []
        for k, p in enumerate(v['project']):
            col = np.array([(37 * k + 20) % 256, 255 - (23 * k) % 200, (91 * k + 60) % 256]) / 255.0; cols.append(col)
            s = o3d.geometry.TriangleMesh.create_sphere(float(v.get('anchor_r', 0.12)), 10); s.translate(p); s.paint_uniform_color(col)
            vis.add_geometry(s, reset_bounding_box=False)
        ro.light_on = False
        ctr.set_lookat(v['lookat']); ctr.set_front(v['front']); ctr.set_up(v['up']); ctr.set_zoom(v['zoom'])
        vis.poll_events(); vis.update_renderer()
        a2 = np.asarray(vis.capture_screen_float_buffer(do_render=True)); ro.light_on = True
        for col in cols:
            m2 = np.where(np.abs(a2 - col).max(2) < 0.02)
            proj.append([float(m2[1].mean()), float(m2[0].mean()), 0.0, None] if len(m2[0]) else [-1.0, -1.0, 0.0, None])
    im = (img * 255).astype(np.uint8); m = np.where((im < 248).any(2))
    # robust crop: ignore the 0.3 % most isolated stray points so a few flyers do not leave large white margins
    box = ([int(np.percentile(m[0], 0.3)), int(np.percentile(m[0], 99.7)), int(np.percentile(m[1], 0.3)), int(np.percentile(m[1], 99.7))]
           if len(m[0]) else [0, H - 1, 0, W - 1])
    results.append((v['name'], im, box, proj))
vis.destroy_window()

if job.get('shared_crop', True):
    b = np.array([r[2] for r in results]); box = [b[:, 0].min(), b[:, 1].max(), b[:, 2].min(), b[:, 3].max()]
for name, im, own, proj in results:
    y0, y1, x0, x1 = box if job.get('shared_crop', True) else own
    y0, y1, x0, x1 = int(max(y0 - pad, 0)), int(min(y1 + pad, H)), int(max(x0 - pad, 0)), int(min(x1 + pad, W))
    o3d.io.write_image(os.path.join(job['out_dir'], name + '.png'), o3d.geometry.Image(np.ascontiguousarray(im[y0:y1, x0:x1])))
    json.dump({'crop': [y0, y1, x0, x1], 'proj': [[u - x0, w - y0, z, occ] for u, w, z, occ in proj]},
              open(os.path.join(job['out_dir'], name + '.json'), 'w'))
    print('rendered', name)
