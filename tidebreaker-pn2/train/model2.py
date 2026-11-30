"""Policy net v2 (matches pnet2.hpp): residual MLP with RMSNorm, per-row low-bit fake quantization (STE) and
export to the rANS + 15-bit CJK format read by pnet2::decode."""
import struct
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

NMOVE, NACT, NTHR, NMEL, NDASH = 17, 5, 45, 16, 16
HEADS = [('move', 0, NMOVE), ('act', 17, NACT), ('thr', 22, NTHR), ('mel', 67, NMEL), ('dash', 83, NDASH)]
NPOL = 99; O_VAL = 99; NOUT = 100
O_MOVE, O_ACT, O_THR, O_MEL, O_DASH = 0, 17, 22, 67, 83


def rms(h): return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)


def quant(w, lev):
    """per-row symmetric quantization to `lev` levels; returns (dequantized, integer levels, row scales)"""
    m = (lev - 1) // 2
    a = w.abs()
    if lev == 3:
        thr = 0.7 * a.mean(1, keepdim=True)
        mask = (a > thr).to(w.dtype)
        s = (a * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
        q = torch.sign(w) * mask
    else:
        r = w.pow(2).mean(1, keepdim=True).sqrt()
        s = torch.minimum(a.amax(1, keepdim=True), 3.0 * r).clamp(min=1e-8) / m
        q = torch.clamp(torch.round(w / s), -m, m)
    return q * s, q, s.squeeze(1)


class Net(nn.Module):
    """lev = (levels for input layer, blocks, output layer); None = float (no fake quantization)"""
    def __init__(s, nf, H, K, nout=NOUT, lev=None, drop=0.0):
        super().__init__()
        s.inp = nn.Linear(nf, H); s.blk = nn.ModuleList(nn.Linear(H, H) for _ in range(K)); s.out = nn.Linear(H, nout)
        s.g = nn.Parameter(torch.ones(K, H)); s.go = nn.Parameter(torch.ones(H)); s.lev = lev; s.drop = drop
        for L in s.blk: nn.init.normal_(L.weight, std=0.5 / H ** 0.5); nn.init.zeros_(L.bias)
    def lin(s, L, x, lv):
        w = L.weight
        if lv: wq, _, _ = quant(w, lv); w = w + (wq - w).detach()
        return F.linear(x, w, L.bias)
    def forward(s, x):
        lv = s.lev or (None, None, None)
        h = s.lin(s.inp, x, lv[0])
        for k, L in enumerate(s.blk):
            y = F.relu(rms(h) * s.g[k])
            if s.drop and s.training: y = F.dropout(y, s.drop)
            h = h + s.lin(L, y, lv[1])
        return s.lin(s.out, F.relu(rms(h) * s.go), lv[2])


def rans_encode(sym, freq):
    """byte-wise rANS (32-bit state, L = 2^23, 12-bit frequencies); returns bytes in decoding order"""
    cum = np.concatenate([[0], np.cumsum(freq)]).astype(np.int64)
    L = 1 << 23; x = L; out = bytearray()
    fr = [int(v) for v in freq]; cu = [int(v) for v in cum]
    for s in reversed(sym.tolist()):
        f = fr[s]; xmax = ((L >> 12) << 8) * f
        while x >= xmax: out.append(x & 255); x >>= 8
        x = ((x // f) << 12) + (x % f) + cu[s]
    out.reverse()
    return struct.pack('<I', x) + bytes(out)


def norm_freq(counts, total=4096):
    c = np.asarray(counts, np.float64); f = np.where(c > 0, np.maximum(1, np.round(c * total / c.sum())), 0).astype(np.int64)
    f[np.argmax(f)] += total - f.sum()
    return f


def export(model, mu, sd, path, name='PNET2_W'):
    lv = model.lev or (15, 15, 15)
    nf, H, K, nout = model.inp.in_features, model.inp.out_features, len(model.blk), model.out.out_features
    b = bytearray(b'P2') + struct.pack('<HHHH', nf, H, K, nout)
    isd = 1.0 / np.asarray(sd, np.float64)
    b += np.asarray(mu, np.float32).tobytes() + isd.astype(np.float32).tobytes()
    sizes = []
    with torch.no_grad():
        for L, lev in [(model.inp, lv[0])] + [(B, lv[1]) for B in model.blk] + [(model.out, lv[2])]:
            _, q, s = quant(L.weight.double(), lev)
            m = (lev - 1) // 2
            sym = (q.cpu().numpy().astype(np.int64) + m).reshape(-1)
            freq = norm_freq(np.bincount(sym, minlength=lev))
            data = rans_encode(sym, freq)
            b += struct.pack('<HHB', L.weight.shape[0], L.weight.shape[1], lev) + struct.pack(f'<{lev}H', *freq.tolist())
            b += s.float().cpu().numpy().astype(np.float32).tobytes() + L.bias.detach().float().cpu().numpy().astype(np.float32).tobytes()
            b += struct.pack('<I', len(data)) + data
            p = np.bincount(sym, minlength=lev) / len(sym); ent = -(p[p > 0] * np.log2(p[p > 0])).sum()
            sizes.append((tuple(L.weight.shape), lev, len(data), round(8 * len(data) / len(sym), 3), round(float(ent), 3)))
        b += model.g.detach().float().cpu().numpy().astype(np.float32).tobytes() + model.go.detach().float().cpu().numpy().astype(np.float32).tobytes()
    bits = np.unpackbits(np.frombuffer(bytes(b), np.uint8), bitorder='little')
    pad = (-len(bits)) % 15
    bits = np.concatenate([bits, np.zeros(pad, np.uint8)]).reshape(-1, 15)
    vals = (bits.astype(np.int64) << np.arange(15)).sum(1)
    s = ''.join(chr(0x4E00 + int(v)) for v in vals)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(f'// policy net v2 {nf}->{H}x{K}->{nout}, levels {lv}, rANS, 15 bits per char\n#pragma once\nstatic const char* const {name}[] = {{\n')
        for i in range(0, len(s), 2000): f.write('u8"' + s[i:i + 2000] + '",\n')
        f.write('nullptr};\n')
    return len(s), len(b), sizes
