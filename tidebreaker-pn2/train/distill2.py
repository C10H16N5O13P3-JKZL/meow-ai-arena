#!/usr/bin/env python3
"""Distil a (RL) teacher into a quantized student on RL rollout states (ppo2 --dump shards: features, legal acts,
safety masks) plus optional BC shards. Loss = KL(teacher || student) per head with the deployment masks applied;
direction heads are weighted by the teacher's probability of that action type.
python distill2.py --teacher rl/x.pt --dump rl/dump_x --bc data/base --H 512 --K 6 --lev 7,3,15 --out s.pt --export s.hpp"""
import argparse, glob, json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model2 as M
ap = argparse.ArgumentParser()
ap.add_argument('--teacher', required=True); ap.add_argument('--dump', required=True); ap.add_argument('--bc', default='')
ap.add_argument('--bc-rows', type=int, default=1500000); ap.add_argument('--max-rows', type=int, default=6000000)
ap.add_argument('--H', type=int, default=512); ap.add_argument('--K', type=int, default=6); ap.add_argument('--lev', default='7,3,15')
ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--qat-start', type=int, default=2); ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--bs', type=int, default=8192); ap.add_argument('--init', default='')
ap.add_argument('--out', required=True); ap.add_argument('--export', default=''); ap.add_argument('--seed', type=int, default=3)
a = ap.parse_args(); dev = 'cuda'; torch.manual_seed(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True
NF = 434; NL = M.NACT + M.NMOVE + M.NDASH
ck = torch.load(a.teacher, weights_only=False)
mu, sd = ck['mu'], ck['sd']
teacher = M.Net(NF, ck['H'], ck['K']).to(dev); teacher.load_state_dict(ck['state']); teacher.eval()
# rollout states
files = sorted(glob.glob(os.path.join(a.dump, '*.f16')))
parts, n = [], 0
for f in reversed(files):                       # newest first
    m = np.fromfile(f, np.float16).reshape(-1, NF + NL); parts.append(m); n += len(m)
    if n >= a.max_rows: break
D = np.concatenate(parts); X = D[:, :NF]; MK = D[:, NF:].astype(bool); del D
if a.bc:
    bfiles = sorted(sum((glob.glob(os.path.join(d, '*.bin')) for d in a.bc.split(',')), []))
    rng = np.random.default_rng(a.seed); per = a.bc_rows // max(1, len(bfiles)); bx = []
    for b in bfiles:
        R = json.load(open(b[:-4] + '.json'))['row']; m = np.memmap(b, dtype=np.float32, mode='r').reshape(-1, R)
        idx = np.sort(rng.choice(len(m), size=min(per, len(m)), replace=False)); bx.append(np.asarray(m[idx, :NF], np.float16))
    bx = np.concatenate(bx)
    X = np.concatenate([X, bx]); MK = np.concatenate([MK, np.ones((len(bx), NL), bool)])
print(f'{len(X)} states ({len(files)} dump shards, bc rows {a.bc_rows if a.bc else 0})', flush=True)
Xt = torch.from_numpy(X).to(dev); MKt = torch.from_numpy(MK).to(dev); del X, MK
te = torch.arange(0, len(Xt), 50, device=dev); trm = torch.ones(len(Xt), dtype=torch.bool, device=dev); trm[te] = False
tr = torch.nonzero(trm).squeeze(1)
mu_t = torch.tensor(mu, dtype=torch.float32, device=dev); sd_t = torch.tensor(sd, dtype=torch.float32, device=dev)
norm = lambda x: (x.float() - mu_t) / sd_t
lev = tuple(int(v) for v in a.lev.split(','))
net = M.Net(NF, a.H, a.K).to(dev)
if a.init: net.load_state_dict(torch.load(a.init, weights_only=False)['state'])


def masked(z, mk):
    z = z.clone()
    z[:, M.O_ACT:M.O_ACT + M.NACT] = z[:, M.O_ACT:M.O_ACT + M.NACT].masked_fill(~mk[:, :M.NACT], -1e9)
    z[:, M.O_MOVE:M.O_MOVE + M.NMOVE] = z[:, M.O_MOVE:M.O_MOVE + M.NMOVE].masked_fill(~mk[:, M.NACT:M.NACT + M.NMOVE], -1e9)
    z[:, M.O_DASH:M.O_DASH + M.NDASH] = z[:, M.O_DASH:M.O_DASH + M.NDASH].masked_fill(~mk[:, M.NACT + M.NMOVE:], -1e9)
    return z


def loss_fn(zs, zt, mk, report=False):
    zs, zt = masked(zs, mk), masked(zt, mk)
    pa = F.softmax(zt[:, M.O_ACT:M.O_ACT + M.NACT], -1)
    w = {'move': 1.0, 'act': 1.0, 'thr': 0.1 + pa[:, 1], 'mel': 0.1 + pa[:, 2], 'dash': 0.1 + pa[:, 3]}
    tot = 0; rep = {}
    for nm, o, n in M.HEADS:
        pt = F.softmax(zt[:, o:o + n], -1); ls = F.log_softmax(zs[:, o:o + n], -1)
        kl = (pt * (torch.log(pt.clamp(min=1e-9)) - ls)).sum(-1)
        tot = tot + (kl * w[nm]).mean() if torch.is_tensor(w[nm]) else tot + kl.mean() * w[nm]
        if report: rep[nm] = (kl.mean().item(), (zs[:, o:o + n].argmax(1) == zt[:, o:o + n].argmax(1)).float().mean().item())
    tot = tot + 0.5 * F.mse_loss(torch.sigmoid(zs[:, M.O_VAL]), torch.sigmoid(zt[:, M.O_VAL]))
    return tot, rep


opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
spe = math.ceil(len(tr) / a.bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * spe, pct_start=0.1)
t0 = time.time()
for ep in range(a.epochs):
    if ep >= a.qat_start: net.lev = lev
    net.train(); perm = tr[torch.randperm(len(tr), device=dev)]
    for i in range(0, len(perm), a.bs):
        b = perm[i:i + a.bs]; x = norm(Xt[b])
        with torch.no_grad(): zt = teacher(x)
        loss, _ = loss_fn(net(x), zt, MKt[b])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sch.step()
    net.eval(); reps = []
    with torch.no_grad():
        for i in range(0, len(te), 32768):
            b = te[i:i + 32768]; x = norm(Xt[b]); reps.append(loss_fn(net(x), teacher(x), MKt[b], True)[1])
    rep = {k: np.mean([r[k][0] for r in reps]) for k in reps[0]}; agr = {k: np.mean([r[k][1] for r in reps]) for k in reps[0]}
    print(f'ep {ep} KL ' + ' '.join(f'{k} {rep[k]:.3f}' for k in rep) + ' | argmax agree ' + ' '.join(f'{k} {agr[k]:.3f}' for k in agr) +
          f'  qat={net.lev} {time.time() - t0:.0f}s', flush=True)
torch.save({'state': net.state_dict(), 'mu': mu, 'sd': sd, 'H': a.H, 'K': a.K, 'lev': lev}, a.out)
if a.export:
    net.lev = lev; net = net.cpu().double()
    nch, nby, sizes = M.export(net, mu, sd, a.export)
    print(f'exported {a.export}: {nch} chars, {nby} bytes; ' + '; '.join(f'{s[0]} L{s[1]} {s[3]}b/w' for s in sizes))
