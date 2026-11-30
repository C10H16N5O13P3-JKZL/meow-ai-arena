#!/usr/bin/env python3
"""PPO for policy net v2 against a mix of external bots (referee protocol) and self-play.
python ppo2.py --init t1.pt --out rl/a.pt [--envs 1024 --ext-frac 0.65 --iters 400]"""
import argparse, ctypes, os, sys, time, copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model2 as M
ap = argparse.ArgumentParser()
ap.add_argument('--init', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--lib', default=os.path.expanduser('~/tb/bc2/src/librlenv2.so'))
ap.add_argument('--maps', default='twinlakes,yinyang,stonecircle,skybridge,ruins,icefloes')
ap.add_argument('--envs', type=int, default=1024); ap.add_argument('--ext-frac', type=float, default=0.65)
ap.add_argument('--top', default='w_haharry846:25,w_dotbot755:12,w_superqwen684:10,w_tailqaq664:10,w_lite661:8,w_nekozero569:8,w_haharry763:7,p777:8,p507:3')
ap.add_argument('--weak', default='astra:3,fable:2,opus:2,sol:2,kimi:2,fix2:2')
ap.add_argument('--weak-share', type=float, default=0.15, help='share of ALL games played against weak bots')
ap.add_argument('--T', type=int, default=64); ap.add_argument('--iters', type=int, default=400)
ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--mb', type=int, default=8192)
ap.add_argument('--gamma', type=float, default=0.997); ap.add_argument('--lam', type=float, default=0.95)
ap.add_argument('--clip', type=float, default=0.2); ap.add_argument('--ent', type=float, default=0.003)
ap.add_argument('--kl-bc', type=float, default=0.3); ap.add_argument('--kl-decay', type=float, default=0.995)
ap.add_argument('--vwarm', type=int, default=5); ap.add_argument('--save-every', type=int, default=25)
ap.add_argument('--dump', default='', help='directory for distillation state shards'); ap.add_argument('--dump-frac', type=float, default=0.25)
ap.add_argument('--seed', type=int, default=7)
a = ap.parse_args(); dev = 'cuda'; torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True

# opponent table: top bots share (ext_frac - weak_share), weak bots weak_share, of all games
def parse(s): return [(x.split(':')[0], float(x.split(':')[1])) for x in s.split(',') if x]
top, weak = parse(a.top), parse(a.weak)
ts, ws = sum(w for _, w in top), sum(w for _, w in weak)
bins, wts = [], []
for n, w in top: bins.append(os.path.expanduser(f'~/tb/bin/{n}')); wts.append(w / ts * (a.ext_frac - a.weak_share))
for n, w in weak: bins.append(os.path.expanduser(f'~/tb/bin/{n}')); wts.append(w / ws * a.weak_share)
names = [os.path.basename(b) for b in bins]
nweak = len(weak)

lib = ctypes.CDLL(a.lib)
lib.env2_create.restype = ctypes.c_void_p
lib.env2_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulonglong]
lib.env2_observe.argtypes = [ctypes.c_void_p] * 6
lib.env2_step.argtypes = [ctypes.c_void_p] * 5
NF = lib.env2_nf(); NACT = M.NACT
N = a.envs; B = 2 * N; NEXT = int(N * a.ext_frac)
env = lib.env2_create(N, NEXT, os.path.expanduser('~/tb/maps').encode(), a.maps.encode(), ','.join(bins).encode(),
                      ','.join(f'{w:.6f}' for w in wts).encode(), a.seed)
obs = np.zeros((B, NF), np.float32); legal = np.zeros((B, NACT), np.uint8); agent = np.zeros(B, np.uint8); ext = np.zeros(N, np.int32); safe = np.ones((B, M.NMOVE + M.NDASH), np.uint8)
acts = np.zeros((B, 5), np.int32); rew = np.zeros(B, np.float32); done = np.zeros(N, np.uint8); info = np.zeros(N, np.int32)
P = lambda x: x.ctypes.data_as(ctypes.c_void_p)

ck = torch.load(a.init, weights_only=False)
mu = torch.tensor(ck['mu'], dtype=torch.float32, device=dev); sd = torch.tensor(ck['sd'], dtype=torch.float32, device=dev)
net = M.Net(NF, ck['H'], ck['K']).to(dev); net.load_state_dict(ck['state'])
anchor = copy.deepcopy(net).eval()
opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
norm = lambda x: (x - mu) / sd


def dists(z, lg):
    # lg = [legal acts (5), safe moves (17), safe dash dirs (16)]
    za = z[:, M.O_ACT:M.O_ACT + NACT].masked_fill(lg[:, :NACT] == 0, -1e9)
    zm = z[:, M.O_MOVE:M.O_MOVE + M.NMOVE].masked_fill(lg[:, NACT:NACT + M.NMOVE] == 0, -1e9)
    zd = z[:, M.O_DASH:M.O_DASH + M.NDASH].masked_fill(lg[:, NACT + M.NMOVE:] == 0, -1e9)
    return [zm, za, z[:, M.O_THR:M.O_THR + M.NTHR], z[:, M.O_MEL:M.O_MEL + M.NMEL], zd]


def logp_ent(z, lg, ac):
    lps = [F.log_softmax(d, -1) for d in dists(z, lg)]
    lp = lps[0].gather(1, ac[:, :1]).squeeze(1) + lps[1].gather(1, ac[:, 1:2]).squeeze(1)
    for h, code in ((2, 1), (3, 2), (4, 3)):
        lp = lp + torch.where(ac[:, 1] == code, lps[h].gather(1, ac[:, h:h + 1]).squeeze(1), torch.zeros_like(lp))
    ent = -(lps[0].exp() * lps[0]).sum(1) - (lps[1].exp() * lps[1].clamp(min=-30)).sum(1)
    return lp, ent, lps


value = lambda z: 2 * torch.sigmoid(z[:, M.O_VAL]) - 1
lib.env2_observe(env, P(obs), P(legal), P(agent), P(ext), P(safe))
t0 = time.time(); total = 0; ep_len = []; res_by = {}; dumpn = 0
if a.dump: os.makedirs(a.dump, exist_ok=True)
for it in range(a.iters):
    O = torch.zeros((a.T, B, NF), device=dev); NL = NACT + M.NMOVE + M.NDASH
    LG = torch.zeros((a.T, B, NL), dtype=torch.uint8, device=dev)
    AC = torch.zeros((a.T, B, 5), dtype=torch.long, device=dev); LP = torch.zeros((a.T, B), device=dev)
    V = torch.zeros((a.T + 1, B), device=dev); R = torch.zeros((a.T, B), device=dev); D = torch.zeros((a.T, B), device=dev)
    AG = torch.zeros((a.T, B), device=dev)
    net.eval(); dump_rows = []
    with torch.no_grad():
        for s in range(a.T):
            x = norm(torch.from_numpy(obs).to(dev)); lg = torch.from_numpy(np.concatenate([legal, safe], 1)).to(dev)
            z = net(x); ds = dists(z, lg)
            ac = torch.stack([torch.distributions.Categorical(logits=d).sample() for d in ds], 1)
            lp, _, _ = logp_ent(z, lg, ac)
            O[s] = x; LG[s] = lg; AC[s] = ac; LP[s] = lp; V[s] = value(z); AG[s] = torch.from_numpy(agent.astype(np.float32)).to(dev)
            if a.dump and s % 4 == 0:
                sel = np.flatnonzero((agent == 1) & (np.random.rand(B) < a.dump_frac))
                dump_rows.append(np.concatenate([obs[sel], legal[sel].astype(np.float32), safe[sel].astype(np.float32)], 1))
            acts[:] = ac.cpu().numpy().astype(np.int32)
            ext_before = ext.copy()
            lib.env2_step(env, P(acts), P(rew), P(done), P(info))
            R[s] = torch.from_numpy(rew).to(dev)
            D[s] = torch.from_numpy(np.repeat(done, 2).astype(np.float32)).to(dev)
            for i in np.flatnonzero(done):
                ep_len.append(int(info[i]))
                if ext_before[i] >= 0:
                    k = names[ext_before[i]].replace('w_', '')
                    ag = 0 if agent[2 * i] == 1 else 1   # agent seat in that game
                    res_by.setdefault(k, []).append(float(rew[2 * i + ag]))
            lib.env2_observe(env, P(obs), P(legal), P(agent), P(ext), P(safe))
        V[a.T] = value(net(norm(torch.from_numpy(obs).to(dev))))
    if dump_rows:
        np.concatenate(dump_rows).astype(np.float16).tofile(os.path.join(a.dump, f'd_{it:05d}.f16')); dumpn += 1
    total += a.T * N
    adv = torch.zeros((a.T, B), device=dev); g = torch.zeros(B, device=dev)
    for s in reversed(range(a.T)):
        nd = 1 - D[s]
        delta = R[s] + a.gamma * V[s + 1] * nd - V[s]
        g = delta + a.gamma * a.lam * nd * g; adv[s] = g
    ret = adv + V[:a.T]
    keep = AG.view(-1) > 0
    Of, LGf, ACf, LPf, ADf, RTf = O.view(-1, NF)[keep], LG.view(-1, NL)[keep], AC.view(-1, 5)[keep], LP.view(-1)[keep], adv.view(-1)[keep], ret.view(-1)[keep]
    ADf = (ADf - ADf.mean()) / (ADf.std() + 1e-8)
    net.train(); st = []
    for ep in range(a.epochs):
        perm = torch.randperm(len(Of), device=dev)
        for i in range(0, len(Of), a.mb):
            b = perm[i:i + a.mb]
            z = net(Of[b]); lp, ent, lps = logp_ent(z, LGf[b], ACf[b])
            ratio = (lp - LPf[b]).exp()
            pl = -torch.min(ratio * ADf[b], ratio.clamp(1 - a.clip, 1 + a.clip) * ADf[b]).mean()
            vl = F.mse_loss(value(z), RTf[b])
            with torch.no_grad(): la = [F.log_softmax(d, -1) for d in dists(anchor(Of[b]), LGf[b])]
            kl = sum((la[h].exp() * (la[h] - lps[h])).sum(1) for h in (0, 1)).mean()
            loss = (pl - a.ent * ent.mean() + a.kl_bc * kl if it >= a.vwarm else 0) + 0.5 * vl
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            st.append((pl.item(), vl.item(), ent.mean().item(), kl.item(), ((ratio - 1).abs() > a.clip).float().mean().item()))
    a.kl_bc *= a.kl_decay
    m = np.mean(st, 0)
    if it % 5 == 0:
        top_s = ' '.join(f'{k[:9]} {np.mean(v[-200:]):+.2f}({len(v)})' for k, v in sorted(res_by.items()))
        print(f'it {it} {total / 1e6:.1f}M pl {m[0]:.3f} vl {m[1]:.3f} ent {m[2]:.2f} kl {m[3]:.3f} clip {m[4]:.2f} eplen {np.mean(ep_len[-1000:]) if ep_len else 0:.0f} '
              f'{total / (time.time() - t0):.0f} st/s | {top_s}', flush=True)
    if (it + 1) % a.save_every == 0 or it + 1 == a.iters:
        c = {'state': net.state_dict(), 'mu': ck['mu'], 'sd': ck['sd'], 'H': ck['H'], 'K': ck['K'], 'lev': None}
        torch.save(c, a.out); torch.save(c, a.out.replace('.pt', f'_{it + 1}.pt'))
print('done', a.out)
