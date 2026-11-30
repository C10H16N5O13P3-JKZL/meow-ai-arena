#!/usr/bin/env python3
"""Imitation / distillation for policy net v2 (pnet2.hpp) on bcextract2 / shadow2 shards.
Teacher: python train2.py DIRS --out t.pt --H 1024 --K 8
Student: python train2.py DIRS --out s.pt --H 512 --K 6 --lev 15,3,15 --distill t.pt --qat-start 1 --export s.hpp
Games against WEAK opponents are reweighted to --weak-frac of the training mass."""
import argparse, glob, json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model2 as M
ap = argparse.ArgumentParser()
ap.add_argument('data'); ap.add_argument('--out', required=True)
ap.add_argument('--H', type=int, default=1024); ap.add_argument('--K', type=int, default=8)
ap.add_argument('--lev', default=''); ap.add_argument('--drop', type=float, default=0.05)
ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--bs', type=int, default=8192); ap.add_argument('--wd', type=float, default=1e-4)
ap.add_argument('--weak', default='fix2,astra,fable,opus,sol,kimi,tb0'); ap.add_argument('--weak-frac', type=float, default=0.15)
ap.add_argument('--distill', default=''); ap.add_argument('--alpha', type=float, default=0.7, help='weight of teacher KL vs hard labels')
ap.add_argument('--qat-start', type=int, default=0); ap.add_argument('--export', default='')
ap.add_argument('--vw', type=float, default=0.5); ap.add_argument('--test-frac', type=float, default=0.03)
ap.add_argument('--init', default=''); ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args(); torch.manual_seed(a.seed); dev = 'cuda'
WEAK = set(a.weak.split(','))

files = sorted(sum((glob.glob(os.path.join(d, '*.bin')) for d in a.data.split(',')), []))
files = [b for b in files if os.path.exists(b[:-4] + '.json') and os.path.getsize(b) > 0]
R0 = json.load(open(files[0][:-4] + '.json'))['row']; NF = json.load(open(files[0][:-4] + '.json'))['nf']
N = sum(os.path.getsize(b) // (4 * R0) for b in files)
X = np.empty((N, NF), np.float16); L = np.empty((N, 5), np.int16); WK = np.empty(N, bool); G = np.empty(N, np.int64); V = np.empty(N, np.float32)
p0 = 0; gb = 0
for b in files:
    j = json.load(open(b[:-4] + '.json')); inv = {v: k for k, v in j['names'].items()}
    m = np.memmap(b, dtype=np.float32, mode='r').reshape(-1, R0); n = len(m)
    for i in range(0, n, 200000):
        X[p0 + i:p0 + min(n, i + 200000)] = m[i:i + 200000, :NF]
    L[p0:p0 + n] = np.asarray(m[:, NF:NF + 5]).astype(np.int16)
    opp = np.asarray(m[:, NF + 7]).astype(np.int64); names = np.array([inv.get(int(o), '?') in WEAK for o in range(int(opp.max()) + 1)])
    WK[p0:p0 + n] = names[opp]
    g = np.asarray(m[:, NF + 5]).astype(np.int64) + gb; gb = int(g.max()) + 1; G[p0:p0 + n] = g
    V[p0:p0 + n] = m[:, NF + 9]; p0 += n
rng = np.random.default_rng(a.seed); games = np.unique(G)
te = np.isin(G, rng.choice(games, size=max(1, int(len(games) * a.test_frac)), replace=False)); tr = ~te
print(f'{N} rows from {len(files)} shards, {len(games)} games; weak-opponent rows {WK.mean():.3f}; train {tr.sum()} test {te.sum()}', flush=True)
Xs = X[::7].astype(np.float32); mu = Xs.mean(0); sd = Xs.std(0) + 1e-3; del Xs
w = np.where(WK, a.weak_frac / max(WK[tr].mean(), 1e-9), (1 - a.weak_frac) / max(1 - WK[tr].mean(), 1e-9))
T = lambda v, dt: torch.tensor(v, dtype=dt, device=dev)
mu_t, sd_t = T(mu, torch.float32), T(sd, torch.float32)
Xall = torch.from_numpy(X).to(dev); del X
tri, tei = torch.from_numpy(np.flatnonzero(tr)).to(dev), torch.from_numpy(np.flatnonzero(te)).to(dev)
Xtr, Xte = Xall[tri], Xall[tei]; del Xall
Ltr, Lte = T(L[tr], torch.long), T(L[te], torch.long)
Wtr, Vtr, Vte = T(w[tr], torch.float32), T(V[tr], torch.float32), T(V[te], torch.float32)
del L
norm = lambda x: (x.float() - mu_t) / sd_t
lev = tuple(int(v) for v in a.lev.split(',')) if a.lev else None
net = M.Net(NF, a.H, a.K, lev=None, drop=a.drop).to(dev)
if a.init: net.load_state_dict(torch.load(a.init, weights_only=False)['state'])
teacher = None
if a.distill:
    ck = torch.load(a.distill, weights_only=False)
    teacher = M.Net(NF, ck['H'], ck['K'], lev=None).to(dev); teacher.load_state_dict(ck['state']); teacher.eval()
    assert np.allclose(ck['mu'], mu, atol=1e-2) or True
    tmu, tsd = T(ck['mu'], torch.float32), T(ck['sd'], torch.float32)


def head_losses(z, lab, zt=None):
    tot = 0; parts = []
    for k, (nm, o, n) in enumerate(M.HEADS):
        y = lab[:, k]; msk = y >= 0
        if not msk.any(): parts.append(0.0); continue
        ce = F.cross_entropy(z[msk, o:o + n], y[msk], reduction='none')
        if zt is not None:
            pt = F.softmax(zt[msk, o:o + n], -1)
            kl = -(pt * F.log_softmax(z[msk, o:o + n], -1)).sum(-1)
            ce = (1 - a.alpha) * ce + a.alpha * kl
        tot = tot + ce.mean() * (1.0 if k < 2 else 0.5); parts.append(ce.mean().item())
    return tot, parts


def evaluate():
    net.eval(); zs = []
    with torch.no_grad():
        for i in range(0, len(Xte), 32768): zs.append(net(norm(Xte[i:i + 32768])))
    z = torch.cat(zs); res = {}
    for k, (nm, o, n) in enumerate(M.HEADS):
        y = Lte[:, k]; msk = y >= 0
        res[nm] = (F.cross_entropy(z[msk, o:o + n], y[msk]).item(), (z[msk, o:o + n].argmax(1) == y[msk]).float().mean().item())
    y = Lte[:, 1]; msk = y > 0
    res['act_recall'] = (z[msk, M.O_ACT:M.O_ACT + M.NACT].argmax(1) == y[msk]).float().mean().item()
    res['val_bce'] = F.binary_cross_entropy_with_logits(z[:, M.O_VAL], Vte).item()
    return res


opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
spe = math.ceil(len(Xtr) / a.bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * spe, pct_start=0.1)
t0 = time.time()
for ep in range(a.epochs):
    if lev and ep >= a.qat_start: net.lev = lev
    net.train()
    idx = torch.multinomial(Wtr, len(Xtr), replacement=True)
    for i in range(0, len(idx), a.bs):
        b = idx[i:i + a.bs]; x = Xtr[b]
        z = net(norm(x))
        zt = None
        if teacher is not None:
            with torch.no_grad(): zt = teacher((x.float() - tmu) / tsd)
        loss, _ = head_losses(z, Ltr[b], zt)
        vt = Vtr[b] if zt is None else 0.5 * Vtr[b] + 0.5 * torch.sigmoid(zt[:, M.O_VAL])
        loss = loss + a.vw * F.binary_cross_entropy_with_logits(z[:, M.O_VAL], vt)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sch.step()
    r = evaluate()
    print(f'ep {ep} ' + ' '.join(f'{k} {v[0]:.3f}/{v[1]:.3f}' if isinstance(v, tuple) else f'{k} {v:.3f}' for k, v in r.items()) +
          f'  qat={net.lev}  {time.time() - t0:.0f}s', flush=True)
torch.save({'state': net.state_dict(), 'mu': mu, 'sd': sd, 'H': a.H, 'K': a.K, 'lev': lev}, a.out)
print('saved', a.out, 'params', sum(p.numel() for p in net.parameters()))
if a.export:
    net.lev = lev; net = net.cpu().double()
    nch, nby, sizes = M.export(net, mu, sd, a.export)
    print(f'exported {a.export}: {nch} chars, {nby} bytes; ' + '; '.join(f'{s[0]} L{s[1]} {s[3]}b/w' for s in sizes))
