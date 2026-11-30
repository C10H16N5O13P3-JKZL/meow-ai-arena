#!/usr/bin/env python3
"""Formal-limit matches with the rank-kit referee (run inside WSL, cwd ~/tb).
python3 run.py A OPP1,OPP2 [--maps all] [--seeds 72941,93563 | --nseeds N --seed-base S] [--jobs 10]
       [--replays DIR] [--out res.jsonl]
Each map x seed is played twice with seats swapped. Scores are from A's point of view."""
import argparse, json, os, subprocess, sys, tempfile, collections, math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

W = Path.home() / 'tb'
MAPS = ['twinlakes', 'yinyang', 'stonecircle', 'skybridge', 'ruins', 'icefloes']
CAUSE = {0: '-', 1: 'dart', 2: 'slash', 3: 'fall'}

ap = argparse.ArgumentParser()
ap.add_argument('a'); ap.add_argument('opps')
ap.add_argument('--maps', default='all'); ap.add_argument('--seeds', default='')
ap.add_argument('--nseeds', type=int, default=0); ap.add_argument('--seed-base', type=int, default=500000)
ap.add_argument('--jobs', type=int, default=10); ap.add_argument('--replays', default='')
ap.add_argument('--out', default=''); ap.add_argument('--quiet', action='store_true')
a = ap.parse_args()
maps = MAPS if a.maps == 'all' else a.maps.split(',')
seeds = [int(s) for s in a.seeds.split(',')] if a.seeds else [a.seed_base + i * 7919 for i in range(a.nseeds)]
opps = a.opps.split(',')
if a.replays: os.makedirs(a.replays, exist_ok=True)


def game(job):
    op, mp, sd, seat = job
    tmp = tempfile.mkdtemp(prefix='g', dir=W / 'runs')
    rp = (Path(a.replays) / f'{a.a}_{op}_{mp}_{sd}_s{seat}.txt') if a.replays else Path(tmp) / 'replay.txt'
    rs = Path(tmp) / 'result.json'
    ent = [(a.a, a.a), (op, op + ('_' if op == a.a else ''))]
    if seat == 1: ent.reverse()
    cmd = [str(W / 'arena'), '--mode', '0', '--map', str(W / 'maps' / f'{mp}.txt'), '--seed', str(sd),
           '--step-ms', '10', '--first-ms', '1000', '--match-cpu-ms', '10000', '--match-wall-ms', '35000',
           '--mem-mb', '512', '--stack-mb', '64', '--replay', str(rp), '--result', str(rs)]
    for b, nm in ent: cmd += ['--bot', str(W / 'bin' / b), '--name', nm]
    subprocess.run(cmd, capture_output=True, timeout=80)
    j = json.loads(rs.read_text())
    me, him = j['seats'][seat], j['seats'][1 - seat]
    w = j['winner']
    sc = 0.5 if w == -1 else (1.0 if w == seat else 0.0)
    for f in rs.parent.iterdir(): f.unlink()
    rs.parent.rmdir()
    return dict(a=a.a, op=op, map=mp, seed=sd, seat=seat, score=sc, steps=j['steps'], end=j['end_reason'],
                cause=me['cause'], dead_t=me['dead_t'], ocause=him['cause'],
                faults=[me['faults'], him['faults']], retired=[me['retired'], him['retired']],
                p99=me['p99_step_ms'], maxms=me['max_step_ms'], cpu=me['total_cpu_ms'], first=me['first_cpu_ms'],
                omax=him['max_step_ms'])


jobs = [(op, mp, sd, st) for op in opps for mp in maps for sd in seeds for st in (0, 1)]
out = open(a.out, 'a') if a.out else None
res = []
with ThreadPoolExecutor(a.jobs) as ex:
    for r in ex.map(game, jobs):
        res.append(r)
        if out: out.write(json.dumps(r) + '\n'); out.flush()
        if not a.quiet:
            print(f"{r['op']:6} {r['map']:11} {r['seed']:7} s{r['seat']} {r['score']:.1f} t={r['steps']:3} "
                  f"die={CAUSE.get(r['cause'], r['cause'])}@{r['dead_t']} max={r['maxms']} omax={r['omax']}", flush=True)

print(f'\n== {a.a}  ({len(seeds)} seeds x {len(maps)} maps x 2 seats per opponent)')
tot = 0
for op in opps:
    rr = [r for r in res if r['op'] == op]
    w = sum(r['score'] == 1 for r in rr); d = sum(r['score'] == .5 for r in rr); l = len(rr) - w - d
    s = (w + .5 * d) / len(rr); tot += s
    flt = sum(len(r['faults'][0]) for r in rr); oflt = sum(len(r['faults'][1]) for r in rr)
    pm = ' '.join(f"{m[:4]}:{sum(r['score'] for r in rr if r['map'] == m):g}/{sum(r['map'] == m for r in rr)}" for m in maps)
    dc = collections.Counter(CAUSE.get(r['cause'], r['cause']) for r in rr if r['score'] < 1 and r['cause'])
    print(f'{op:7} {w:3}/{d}/{l:<3} score={s:.3f}  faults={flt}/{oflt} max={max(r["maxms"] for r in rr)}  {pm}  deaths={dict(dc)}')
print(f'mean score {tot / len(opps):.3f};  my max step {max(r["maxms"] for r in res)} ms, p99 max {max(r["p99"] for r in res)}, '
      f'max match cpu {max(r["cpu"] for r in res):.0f} ms, max first {max(r["first"] for r in res)} ms')
