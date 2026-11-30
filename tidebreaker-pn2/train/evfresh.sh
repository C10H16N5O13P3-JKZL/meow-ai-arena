#!/bin/bash
# usage: evfresh.sh BOT... — 864 games per bot on fresh seeds (base 7000000) against the 9-bot pool, seats swapped.
# Needs the rank-kit match workspace used by run.py: $TB (default ~/tb) with arena, maps/ and bin/<bot> binaries.
S=$(cd "$(dirname "$0")" && pwd); W=${TB:-$HOME/tb}; mkdir -p $W/bc/res
cd $W
for B in "$@"; do
python3 $S/run.py $B w_haharry846,w_dotbot755,w_superqwen684,w_tailqaq664,w_lite661,w_nekozero569,fix2,astra,p777 --nseeds 8 --seed-base 7000000 --jobs ${J:-12} --out bc/res/fresh_$B.jsonl --quiet > /dev/null 2>&1
python3 - $W/bc/res/fresh_$B.jsonl $B <<'PY'
import json, sys, collections, math
B = sys.argv[2]; s = collections.defaultdict(lambda: [0, 0.0]); f = 0; xs = []
for l in open(sys.argv[1]):
    j = json.loads(l); s[j['op']][0] += 1; s[j['op']][1] += j['score']; f += len(j['faults'][0]); xs.append(j['score'])
m = sum(xs) / len(xs); se = math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs) / len(xs))
print(f'{B:10s} all {m:.3f}±{se:.3f} (n={len(xs)})  ' + ' '.join(f'{k.replace("w_", "")[:8]} {v[1]/v[0]:.2f}' for k, v in sorted(s.items())) + f'  myfaults {f}')
PY
done
