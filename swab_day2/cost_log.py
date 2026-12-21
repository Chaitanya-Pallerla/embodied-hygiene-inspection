#!/usr/bin/env python3
"""Cost records for OUR pipeline on 2026-12-01 (to compare with PIVOT / MOKA / VoxPoser / ReKep).

  cost_log.py vlm STAGE SPOT MS TOKENS TOOL_USES "decision"   one Claude call (fresh subagent; duration + total tokens as reported)
        STAGE: select (spot in a travel frame) | correct (VLA, wrist view) | verify (VLM, contact image) | calibration
  cost_log.py step SPOT NAME T0 T1 ["note"]                    wall-clock of a robot step (plan, pre, touch, retract, drive ...)
  cost_log.py resources                                         background: CPU / RAM / GPU of the laptop every 1 s
Output: <day>/vlm_calls.csv, <day>/steps.csv, <day>/resources.csv
"""
import os as _os
REPO_ROOT = _os.environ.get('SWAB_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))  # repository root
import os, sys, csv, time, json, subprocess

DAY = (REPO_ROOT + '/swab_day2/' + time.strftime('%Y-%m-%d')); os.makedirs(DAY, exist_ok=True)


def append(name, header, row):
    p = f'{DAY}/{name}'; new = not os.path.exists(p)
    with open(p, 'a', newline='') as f:
        w = csv.writer(f)
        if new: w.writerow(header)
        w.writerow(row)


cmd = sys.argv[1]
if cmd == 'agent':   # cost_log.py agent STAGE SPOT TRANSCRIPT.output "decision": duration + tokens taken from the subagent transcript
    from datetime import datetime
    st, spot, path = sys.argv[2:5]; dec = sys.argv[5] if len(sys.argv) > 5 else ''
    L = [json.loads(l) for l in open(path) if l.strip()]
    ts = [datetime.fromisoformat(l['timestamp'].replace('Z', '+00:00')).timestamp() for l in L if l.get('timestamp')]
    us = [l['message']['usage'] for l in L if isinstance(l.get('message'), dict) and l['message'].get('usage')]
    u = us[-1]; tok = u['input_tokens'] + u['cache_creation_input_tokens'] + u['cache_read_input_tokens'] + u['output_tokens']
    tu = sum(1 for l in L if isinstance(l.get('message'), dict) and isinstance(l['message'].get('content'), list) for b in l['message']['content'] if isinstance(b, dict) and b.get('type') == 'tool_use')
    ms = round(1000 * (max(ts) - min(ts))); out_tok = sum(x['output_tokens'] for x in us)
    append('vlm_calls.csv', ['t', 'stage', 'spot', 'duration_ms', 'total_tokens', 'tool_uses', 'decision'], [round(time.time(), 1), st, spot, ms, tok, tu, dec])
    print(st, spot, ms, 'ms', tok, 'tokens', out_tok, 'output tokens', tu, 'tool uses')
elif cmd == 'vlm':
    st, spot, ms, tok, tu = sys.argv[2:7]; dec = sys.argv[7] if len(sys.argv) > 7 else ''
    append('vlm_calls.csv', ['t', 'stage', 'spot', 'duration_ms', 'total_tokens', 'tool_uses', 'decision'], [round(time.time(), 1), st, spot, ms, tok, tu, dec])
elif cmd == 'step':
    spot, name, t0, t1 = sys.argv[2:6]; note = sys.argv[6] if len(sys.argv) > 6 else ''
    append('steps.csv', ['spot', 'step', 't0', 't1', 'seconds', 'note'], [spot, name, t0, t1, round(float(t1) - float(t0), 2), note])
elif cmd == 'resources':
    import psutil
    WATCH = ('rtabmap', 'move_base', 'rviz', 'realsense', 'nodelet', 'python3', 'rosbag', 'claude', 'node')
    psutil.cpu_percent(None)
    for p in psutil.process_iter(): p.cpu_percent(None)
    while True:
        time.sleep(1.0); per = {}
        for p in psutil.process_iter(['name', 'cmdline']):
            try:
                nm = p.info['name'] or ''; cl = ' '.join(p.info['cmdline'] or [])
                key = next((k for k in WATCH if k in nm or (k == 'python3' and 'python3' in nm)), None)
                if key == 'python3': key = 'py:' + os.path.basename(next((a for a in (p.info['cmdline'] or [])[1:] if a.endswith('.py')), 'other'))
                if key: per[key] = per.get(key, 0) + p.cpu_percent(None)
            except Exception: pass
        try: gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2).stdout.strip()
        except Exception: gpu = ''
        vm = psutil.virtual_memory()
        append('resources.csv', ['t', 'cpu_total_pct', 'ram_used_gb', 'gpu', 'per_process_cpu_pct'],
               [round(time.time(), 1), psutil.cpu_percent(None), round(vm.used / 1e9, 2), gpu, json.dumps({k: round(v, 1) for k, v in sorted(per.items(), key=lambda kv: -kv[1])[:12]})])
