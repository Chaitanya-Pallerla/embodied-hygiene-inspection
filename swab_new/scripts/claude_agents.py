#!/usr/bin/env python3
"""Claude as VLM (segment labelling) and VLA-style planner (spot choice + action plan) via the Claude API.

Requires: Python >= 3.10 with `pip install anthropic`, and credentials (ANTHROPIC_API_KEY or `ant auth login`).
ROS Noetic's system Python is 3.8, so run this file from a separate venv; it only reads/writes JSON + images
under swab_sim/, so it does not need ROS. The ROS simulation reads the JSON it writes.

  python3.11 claude_agents.py label            -> data/vlm_labels_api.json
  python3.11 claude_agents.py decide           -> data/vla_decision_api.json   (after s5/s6 have run)

Both outputs use the same schema as the session-produced files (vlm_labels.json / vla_decision.json),
so s6/s7 can use either (pass --labels / --decision to choose).
"""
import base64, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA, OUT = os.path.join(ROOT, 'data'), os.path.join(ROOT, 'output')
MODEL = 'claude-opus-5-5'

CATEGORIES = ['floor', 'floor_drain', 'floor_wet_area', 'shackle_line', 'shackle_carousel', 'evisceration_trough',
              'stainless_table', 'cart', 'product_bin', 'tote', 'equipment_frame', 'equipment_housing', 'ice_machine',
              'utensil', 'handwash_sink', 'cleaning_tool', 'hose', 'door', 'wall', 'pipe', 'electrical_box',
              'fan_air_mover', 'waste_container', 'container_stack', 'step_platform', 'ppe', 'overhead_structure',
              'merged_structure', 'unknown']

LABEL_SCHEMA = {
    'type': 'object', 'additionalProperties': False, 'required': ['labels'],
    'properties': {'labels': {'type': 'array', 'items': {
        'type': 'object', 'additionalProperties': False,
        'required': ['id', 'label', 'category', 'hygiene_zone', 'food_contact', 'risk_prior', 'risk_factors',
                     'evidence_frames', 'note'],
        'properties': {
            'id': {'type': 'integer'}, 'label': {'type': 'string'},
            'category': {'type': 'string', 'enum': CATEGORIES},
            'hygiene_zone': {'type': 'integer', 'enum': [1, 2, 3, 4]},
            'food_contact': {'type': 'boolean'},
            'risk_prior': {'type': 'number'},
            'risk_factors': {'type': 'array', 'items': {'type': 'string'}},
            'evidence_frames': {'type': 'array', 'items': {'type': 'integer'}},
            'note': {'type': 'string'}}}}}}

DECISION_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'required': ['selected_candidate', 'ranking', 'justification', 'rejected', 'action_plan', 'abort_conditions'],
    'properties': {
        'selected_candidate': {'type': 'integer'},
        'ranking': {'type': 'array', 'items': {'type': 'integer'}},
        'justification': {'type': 'string'},
        'rejected': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False,
                     'required': ['candidate', 'reason'],
                     'properties': {'candidate': {'type': 'integer'}, 'reason': {'type': 'string'}}}},
        'action_plan': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False,
                        'required': ['step', 'action', 'detail'],
                        'properties': {'step': {'type': 'integer'},
                                       'action': {'type': 'string', 'enum': ['navigate_base', 'stow_arm', 'pre_approach',
                                                  'approach_normal', 'swab_raster', 'retract', 'verify_contact',
                                                  'return_stow', 'log_sample']},
                                       'detail': {'type': 'string'}}}},
        'abort_conditions': {'type': 'array', 'items': {'type': 'string'}}}}

LABEL_SYSTEM = (
    'You are the vision-language component of a mobile manipulator (Clearpath Husky + UR5e) that collects '
    'environmental-monitoring swabs in a poultry processing plant. You receive camera keyframes in which 3D map '
    'segments are painted in colour and marked with their numeric id (Set-of-Marks), plus a table of each '
    "segment's geometry. For every segment id you can see, name the object, assign a category and the sanitation "
    'zone (1 food-contact, 2 non-food-contact next to product, 3 elsewhere in the room, 4 outside the processing '
    'area), and give risk_prior in [0,1]: how likely a Listeria/Salmonella indicator would be found there or how '
    'diagnostically valuable the site is, ignoring whether the robot can reach it. Cite the frame ids you used. '
    'If a segment is not clearly visible, use category "unknown" and a low risk_prior rather than guessing.')

DECIDE_SYSTEM = (
    'You are the decision layer of a swabbing robot (Husky + UR5e) in a poultry plant. You receive candidate swab '
    'spots that already passed a geometric reachability check (inverse kinematics, collision clearance, drivable '
    'base pose), each with its semantic label, sanitation zone, risk score, coverage score and reachability '
    'metrics, plus a camera image of each top candidate. Choose ONE spot to swab next, rank the rest, and say why, '
    'citing the numbers you were given. Prefer high-risk sites, but do not choose a spot whose reachability margin '
    'is poor, or one that duplicates an area already sampled. Then write the action plan the robot should '
    'execute, as ordered steps, and list conditions under which it must abort.')


def _client():
    import anthropic
    return anthropic.Anthropic()


def _img_block(path):
    with open(path, 'rb') as f:
        data = base64.standard_b64encode(f.read()).decode('utf-8')
    return {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': data}}


def _call(system, content, schema, effort='high'):
    import anthropic
    client = _client()
    try:
        with client.beta.messages.stream(
                model=MODEL, max_tokens=64000, system=system,
                thinking={'type': 'adaptive'},
                output_config={'effort': effort, 'format': {'type': 'json_schema', 'schema': schema}},
                betas=['server-side-fallback-2026-07-01'], fallbacks='default',
                messages=[{'role': 'user', 'content': content}]) as stream:
            resp = stream.get_final_message()
    except anthropic.RateLimitError as e:
        sys.exit(f'Rate limited; retry later ({e.message})')
    except anthropic.APIStatusError as e:
        sys.exit(f'API error {e.status_code}: {e.message}')
    except anthropic.APIConnectionError:
        sys.exit('Network error reaching the Claude API')
    if resp.stop_reason == 'refusal':
        cat = resp.stop_details.category if resp.stop_details else None
        sys.exit(f'Request declined (category {cat}); nothing written')
    if resp.stop_reason == 'max_tokens':
        sys.exit('Response hit max_tokens; increase it or send fewer images per call')
    text = next(b.text for b in resp.content if b.type == 'text')
    return json.loads(text), resp.model


def label_segments(batch=8):
    vis = json.load(open(os.path.join(DATA, 'som_visibility.json')))
    table = open(os.path.join(DATA, 'segment_table.txt')).read()
    frames = vis['keyframes']; labels = {}; model = MODEL
    for i in range(0, len(frames), batch):            # several keyframes per request keeps images legible
        chunk = frames[i:i + batch]
        content = []
        for k in chunk:
            content += [{'type': 'text', 'text': f'Keyframe node {k}:'}, _img_block(os.path.join(OUT, 'som', f'{k}.jpg'))]
        ids = sorted({int(s) for s, rows in vis['visibility'].items() if any(r[0] in chunk for r in rows)})
        content.append({'type': 'text', 'text': 'Segment geometry table (height in m above local floor):\n' + table +
                        f'\nLabel these segment ids, which appear in the keyframes above: {ids}'})
        out, model = _call(LABEL_SYSTEM, content, LABEL_SCHEMA, effort='high')
        for lab in out['labels']:
            prev = labels.get(lab['id'])
            if prev is None or len(lab['evidence_frames']) > len(prev['evidence_frames']):
                labels[lab['id']] = dict(lab, source='claude-api-vlm')
        print(f'  frames {chunk}: {len(out["labels"])} labels')
    path = os.path.join(DATA, 'vlm_labels_api.json')
    json.dump({'model': model, 'labels': sorted(labels.values(), key=lambda d: d['id'])}, open(path, 'w'), indent=1)
    print('wrote', path)


def decide(top_k=8):
    cands = json.load(open(os.path.join(DATA, 'ranked_candidates.json')))['ranked'][:top_k]
    content = [{'type': 'text', 'text': 'Already sampled this run: ' +
                json.dumps(json.load(open(os.path.join(DATA, 'ranked_candidates.json'))).get('already_sampled', []))}]
    for c in cands:
        content.append({'type': 'text', 'text': 'Candidate ' + json.dumps({k: v for k, v in c.items() if k != 'q'})})
        if c.get('image'):
            content.append(_img_block(os.path.join(ROOT, c['image'])))
    content.append({'type': 'text', 'text': 'Choose the next swab spot and produce the action plan.'})
    out, model = _call(DECIDE_SYSTEM, content, DECISION_SCHEMA, effort='high')
    out['model'] = model
    path = os.path.join(DATA, 'vla_decision_api.json')
    json.dump(out, open(path, 'w'), indent=1)
    print('wrote', path)


if __name__ == '__main__':
    {'label': label_segments, 'decide': decide}[sys.argv[1] if len(sys.argv) > 1 else 'label']()
