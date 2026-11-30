// pnet2.hpp — policy network v2, shared by bcextract2 / shadow2 / rlenv2 / pbot2 so training and play compute
// exactly the same numbers.
//  * Frame: origin = me at t; u axis -> my estimate of where the opponent is now (last sighting at tb <= t - DELAY,
//    extrapolated by his seen velocity); v axis perpendicular, mirrored so the never-collapsing ground has v >= 0.
//  * Features (NF = 434): v1 situation features, action history, his dart extrapolated to now, and per-candidate
//    geometry: 17 move directions (dart danger along the path, centre, collapse), 45 throw angles (hit coverage over
//    5 opponent motion hypotheses, time to hit, free range), 16 dash directions (end point).
//  * Outputs: move (stop + 16), action type (5), throw angle (45, non-uniform: fine near the target), melee (16),
//    dash (16), value (1).
//  * Weights: residual MLP (input layer, K blocks x += W relu(rms(x) g) + b, output layer after relu(rms(x) g)),
//    each matrix quantized to a few symmetric levels with one float scale per row and rANS-coded; the byte stream is
//    packed 15 bits per CJK character (U+4E00..U+CDFF, all in the BMP).
#pragma once
#include "dart.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pnet2 {
using namespace dart;

constexpr double PI = 3.14159265358979323846;
constexpr int NMOVE = 17, NACT = 5, NTHR = 45, NMEL = 16, NDASH = 16;
constexpr int O_MOVE = 0, O_ACT = O_MOVE + NMOVE, O_THR = O_ACT + NACT, O_MEL = O_THR + NTHR, O_DASH = O_MEL + NMEL;
constexpr int NPOL = O_DASH + NDASH, O_VAL = NPOL, NOUT = NPOL + 1;
constexpr int NF = 434;
// throw angles (degrees) relative to the u axis; positive = toward +v
constexpr double THR_DEG[NTHR] = {-152, -125, -98, -78, -63, -52, -43, -36, -30, -25, -21, -18, -15.5, -13, -11, -9, -7.5, -6,
                                  -4.5, -3, -2, -1, 0, 1, 2, 3, 4.5, 6, 7.5, 9, 11, 13, 15.5, 18, 21, 25, 30, 36,
                                  43, 52, 63, 78, 98, 125, 152};

// ------------------------------------------------------------------ what a bot knows
struct Hist {
    std::vector<Player> myP, opP;
    std::vector<Dart> myD, opD;
    std::vector<char> opVis;
    void put(const Obs& o, i64 delay) {
        const size_t t = size_t(o.t), tb = size_t(std::max<i64>(0, o.t - delay));
        const size_t n = std::max(t, tb) + 1;
        if (myP.size() < n) { myP.resize(n); myD.resize(n); opP.resize(n); opD.resize(n); opVis.resize(n, 0); }
        const int op = 1 - o.seat;
        myP[t] = o.me(); myD[t] = o.my_dart();
        opP[tb] = o.p[op]; opD[tb] = o.d[op]; opVis[tb] = o.p[op].vis ? 1 : 0;
    }
};

struct MapInfo {  // BFS distance (cells) to never-collapsing floor and the cell reached
    int nx = 0, ny = 0;
    std::vector<int> dist, src;
    void build(const Map& M) {
        nx = M.nx; ny = M.ny;
        dist.assign(size_t(nx) * size_t(ny), -1); src.assign(dist.size(), -1);
        std::vector<int> q;
        auto floor = [&](int x, int y) { const int c = M.at(x, y); return c == C_FLOOR || c == C_GRASS; };
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                if (floor(x, y) && M.wave(x, y) < 0) { const int i = y * nx + x; dist[size_t(i)] = 0; src[size_t(i)] = i; q.push_back(i); }
        for (size_t h = 0; h < q.size(); ++h) {
            const int i = q[h], x = i % nx, y = i / nx;
            const int dx[4] = {1, -1, 0, 0}, dy[4] = {0, 0, 1, -1};
            for (int k = 0; k < 4; ++k) {
                const int a = x + dx[k], b = y + dy[k];
                if (a < 0 || b < 0 || a >= nx || b >= ny || !floor(a, b)) continue;
                const int j = b * nx + a;
                if (dist[size_t(j)] >= 0) continue;
                dist[size_t(j)] = dist[size_t(i)] + 1; src[size_t(j)] = src[size_t(i)]; q.push_back(j);
            }
        }
    }
    int cell(double x, double y) const {
        const int cx = std::clamp(int(x / CELL), 0, nx - 1), cy = std::clamp(int(y / CELL), 0, ny - 1);
        return cy * nx + cx;
    }
    double cdist(double x, double y) const { const int d = dist[size_t(cell(x, y))]; return d < 0 ? 40.0 : double(d); }
    void toSafe(double x, double y, double& dx, double& dy) const {
        const int s = src[size_t(cell(x, y))];
        if (s < 0) { dx = dy = 0; return; }
        dx = (s % nx + 0.5) * CELL - x; dy = (s / nx + 0.5) * CELL - y;
    }
};

struct Frame {
    double ox = 0, oy = 0, ux = 1, uy = 0, vx = 0, vy = 1, ex = 0, ey = 0;
    double pu(double x, double y) const { return (x - ox) * ux + (y - oy) * uy; }
    double pv(double x, double y) const { return (x - ox) * vx + (y - oy) * vy; }
    double du(double x, double y) const { return x * ux + y * uy; }
    double dv(double x, double y) const { return x * vx + y * vy; }
    double angDeg(double x, double y) const { return std::atan2(dv(x, y), du(x, y)) * 180.0 / PI; }
    int bin(double x, double y, int n) const {
        const double a = std::atan2(dv(x, y), du(x, y));
        const int b = int(std::lround(a / (2 * PI / n)));
        return ((b % n) + n) % n;
    }
    void dirDeg(double deg, double& x, double& y) const {
        const double a = deg * PI / 180.0, c = std::cos(a), s = std::sin(a);
        x = c * ux + s * vx; y = c * uy + s * vy;
    }
    void dirBin(int b, int n, double& x, double& y) const { dirDeg(b * 360.0 / n, x, y); }
};
inline int thrBin(double deg) {
    int b = 0;
    double best = 1e9;
    for (int i = 0; i < NTHR; ++i) {
        double d = std::fabs(deg - THR_DEG[i]);
        d = std::min(d, 360 - d);
        if (d < best) { best = d; b = i; }
    }
    return b;
}

// ------------------------------------------------------------------ geometry helpers
inline bool blockedAt(const Config& cf, const Map& M, double x, double y, i64 t) {
    if (x <= 0 || y <= 0 || x >= double(M.width()) || y >= double(M.height())) return true;
    const int c = cell_at_step(cf, M, int(x / CELL), int(y / CELL), t);
    return c == C_WALL || c == C_PIT;
}
inline double ray(const Config& cf, const Map& M, double x, double y, double dx, double dy, i64 t, double cap) {
    for (double s = 125; s <= cap; s += 125)
        if (blockedAt(cf, M, x + dx * s, y + dy * s, t)) return s;
    return cap;
}
inline double groundLeftAt(const Config& cf, const Map& M, double x, double y, i64 t) {
    if (x <= 0 || y <= 0 || x >= double(M.width()) || y >= double(M.height())) return -1;
    const int w = M.wave(int(x / CELL), int(y / CELL));
    if (w < 0) return 99;
    return double(wave_fall_step(cf, w) - t);
}
inline double gl(double v) { return v > 60 ? 2.0 : v / 30.0; }
inline double segDist(double px, double py, double ax, double ay, double bx, double by) {
    const double dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy;
    double s = L2 > 0 ? ((px - ax) * dx + (py - ay) * dy) / L2 : 0;
    s = s < 0 ? 0 : s > 1 ? 1 : s;
    return std::hypot(px - ax - s * dx, py - ay - s * dy);
}
// a flying dart, advanced one step at a time without walls; returns false once it is not flying
struct DP {
    i64 st = D_HAND, age = 0;
    double x = 0, y = 0, dx = 1, dy = 0, left = 0;
    bool step(const Config& cf, double ox, double oy) {
        if (st == D_OUT) {
            double len = double(std::max(cf.dart_vmin, cf.dart_v - age * cf.dart_dec));
            if (len >= left) { len = left; st = D_BACK; age = 0; left = 0; x += dx * len; y += dy * len; return true; }
            x += dx * len; y += dy * len; left -= len; ++age;
            return true;
        }
        if (st == D_BACK || st == D_CALL) {
            double len;
            if (st == D_BACK) {
                if (age < cf.dart_hang) { ++age; return true; }
                len = double(std::min(cf.ret_v, cf.ret_v0 + (age - cf.dart_hang) * cf.ret_acc));
            } else len = double(std::min(cf.recall_v, cf.ret_v0 + age * cf.ret_acc));
            const double ddx = ox - x, ddy = oy - y, L = std::hypot(ddx, ddy);
            if (L <= len || L < 1) { x = ox; y = oy; st = D_HAND; return false; }
            x += ddx / L * len; y += ddy / L * len; ++age;
            return true;
        }
        return false;
    }
};
inline DP fromDart(const Dart& d) {
    DP p; p.st = d.st; p.age = d.age; p.x = double(d.x); p.y = double(d.y); p.left = double(d.left);
    const double L = std::hypot(double(d.vx), double(d.vy));
    if (L > 0) { p.dx = double(d.vx) / L; p.dy = double(d.vy) / L; }
    return p;
}
inline int lastSeen(const Hist& h, i64 tb) {
    for (i64 u = std::min<i64>(tb, i64(h.opVis.size()) - 1); u >= 0; --u)
        if (h.opVis[size_t(u)]) return int(u);
    return -1;
}
inline double clampd(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }

// ------------------------------------------------------------------ features
inline void features(const Config& cf, const Map& M, const MapInfo& mi, const Hist& h, i64 t, float* f, Frame& fr) {
    const i64 D = cf.delay, tb = std::max<i64>(0, t - D);
    const Player& P = h.myP[size_t(t)];
    const Dart& MD = h.myD[size_t(t)];
    const int tl = lastSeen(h, tb);
    Player O;
    if (tl >= 0) O = h.opP[size_t(tl)];
    else { O.x = M.width() - P.x; O.y = M.height() - P.y; O.vx = O.vy = 0; O.st = S_FREE; }
    const double stale = tl >= 0 ? double(t - tl) : 30.0;
    const double kk = std::min(stale, 8.0);
    fr.ex = double(O.x) + double(O.vx) * kk; fr.ey = double(O.y) + double(O.vy) * kk;
    fr.ox = double(P.x); fr.oy = double(P.y);
    double ux = fr.ex - fr.ox, uy = fr.ey - fr.oy, L = std::hypot(ux, uy);
    if (L < 1) { ux = 1; uy = 0; L = 1; }
    fr.ux = ux / L; fr.uy = uy / L; fr.vx = -fr.uy; fr.vy = fr.ux;
    double sx, sy; mi.toSafe(fr.ox, fr.oy, sx, sy);
    double side = fr.dv(sx, sy);
    if (std::fabs(side) < 1) side = fr.dv(double(O.vx), double(O.vy));
    if (side < 0) { fr.vx = -fr.vx; fr.vy = -fr.vy; }

    int n = 0;
    auto put = [&](double v) { f[n++] = float(v); };
    auto oneSt = [&](i64 st) { for (int s = 0; s < 11; ++s) put(st == s ? 1 : 0); };
    auto oneD = [&](i64 st) { for (int s = 0; s < 7; ++s) put(st == s ? 1 : 0); };
    auto fc = [&](i64 a) { return double(Game::icos_face(a)); };
    auto fs = [&](i64 a) { return double(Game::isin_face(a)); };
    // ---- A. v1 situation features (139)
    put(double(t) / 400.0);
    put(clampd(double(cf.col_start - t) / 100.0, -1, 3));
    put(gl(groundLeftAt(cf, M, fr.ox, fr.oy, t)));
    put(gl(groundLeftAt(cf, M, fr.ex, fr.ey, t)));
    put(mi.cdist(fr.ox, fr.oy) / 20.0);
    put(mi.cdist(fr.ex, fr.ey) / 20.0);
    put(L / 10000.0);
    put(std::hypot(double(O.x) - fr.ox, double(O.y) - fr.oy) / 10000.0);
    put(std::min(stale, 30.0) / 10.0);
    put(tl == tb ? 1 : 0);
    put(fr.pu(double(O.x), double(O.y)) / 10000.0); put(fr.pv(double(O.x), double(O.y)) / 10000.0);
    put(fr.du(double(O.vx), double(O.vy)) / 1000.0); put(fr.dv(double(O.vx), double(O.vy)) / 1000.0);
    oneSt(P.st);
    put(double(P.timer) / 20.0); put(double(P.cd) / 60.0); put(double(P.expose) / 10.0);
    put(fr.du(double(P.vx), double(P.vy)) / 1000.0); put(fr.dv(double(P.vx), double(P.vy)) / 1000.0);
    put(fr.du(fc(P.face), fs(P.face)) / 1000.0); put(fr.dv(fc(P.face), fs(P.face)) / 1000.0);
    put(fr.du(double(P.ax), double(P.ay)) / 1000.0); put(fr.dv(double(P.ax), double(P.ay)) / 1000.0);
    put(P.alive ? 1 : 0);
    oneSt(O.st);
    put(double(O.timer) / 20.0); put(double(O.cd) / 60.0);
    put(fr.du(fc(O.face), fs(O.face)) / 1000.0); put(fr.dv(fc(O.face), fs(O.face)) / 1000.0);
    put(fr.du(double(O.ax), double(O.ay)) / 1000.0); put(fr.dv(double(O.ax), double(O.ay)) / 1000.0);
    for (int back : {2, 4, 8}) {
        const Player& Q = h.myP[size_t(std::max<i64>(0, t - back))];
        put(fr.pu(double(Q.x), double(Q.y)) / 3000.0); put(fr.pv(double(Q.x), double(Q.y)) / 3000.0);
    }
    for (int back : {2, 4, 8}) {
        const Player& Q = tl >= 0 ? h.opP[size_t(std::max<i64>(0, tl - back))] : O;
        put(fr.du(double(Q.x - O.x), double(Q.y - O.y)) / 3000.0); put(fr.dv(double(Q.x - O.x), double(Q.y - O.y)) / 3000.0);
    }
    const Dart& HD = h.opD[size_t(tb)];
    auto dart = [&](const Dart& d) {
        oneD(d.st);
        put(fr.pu(double(d.x), double(d.y)) / 10000.0); put(fr.pv(double(d.x), double(d.y)) / 10000.0);
        put(fr.du(double(d.vx), double(d.vy)) / 1000.0); put(fr.dv(double(d.vx), double(d.vy)) / 1000.0);
        put(double(d.left) / 8000.0); put(double(d.age) / 30.0);
        put(std::hypot(double(d.x) - fr.ox, double(d.y) - fr.oy) / 10000.0);
    };
    dart(MD);
    dart(HD);
    {
        double a = fr.du(sx, sy), b = fr.dv(sx, sy), l = std::hypot(a, b);
        put(l > 1 ? a / l : 0); put(l > 1 ? b / l : 0);
        double qx, qy; mi.toSafe(fr.ex, fr.ey, qx, qy);
        a = fr.du(qx, qy); b = fr.dv(qx, qy); l = std::hypot(a, b);
        put(l > 1 ? a / l : 0); put(l > 1 ? b / l : 0);
    }
    double rayNow[16];
    for (i64 when : {t, t + 25})
        for (int j = 0; j < 16; ++j) {
            double dx, dy; fr.dirBin(j, 16, dx, dy);
            const double r = ray(cf, M, fr.ox, fr.oy, dx, dy, when, 6000);
            if (when == t) rayNow[j] = r;
            put(r / 6000.0);
        }
    for (int j = 0; j < 8; ++j) {
        double dx, dy; fr.dirBin(j, 8, dx, dy);
        put(ray(cf, M, fr.ex, fr.ey, dx, dy, t, 4000) / 4000.0);
    }
    put(wall_between(M, P.x, P.y, i64(fr.ex), i64(fr.ey)) ? 1 : 0);
    put(MD.st == D_HAND ? 1 : 0);
    put(HD.st == D_HAND ? 1 : 0);
    // ---- B. action history (7): steps since an action started, capped at 60
    auto since = [&](const std::vector<Player>& v, i64 from, std::initializer_list<i64> sts) {
        for (i64 u = from; u > 0 && from - u < 60; --u) {
            const i64 a = v[size_t(u)].st, b = v[size_t(u - 1)].st;
            bool in = false, was = false;
            for (i64 s : sts) { in = in || a == s; was = was || b == s; }
            if (in && !was) return double(from - u);
        }
        return 60.0;
    };
    put(since(h.myP, t, {S_THROW}) / 60.0); put(since(h.myP, t, {S_SLASH, S_KICK}) / 60.0);
    put(since(h.myP, t, {S_DASH}) / 60.0); put(since(h.myP, t, {S_RECALL}) / 60.0);
    const i64 hs = tl >= 0 ? tl : 0;
    put((since(h.opP, hs, {S_THROW}) + double(t - hs)) / 60.0);
    put((since(h.opP, hs, {S_SLASH, S_KICK}) + double(t - hs)) / 60.0);
    put((since(h.opP, hs, {S_DASH}) + double(t - hs)) / 60.0);
    // ---- C. his dart extrapolated to now (4) and its path over the next 8 steps
    DP hd = fromDart(HD);
    bool hfly = hd.st == D_OUT || hd.st == D_BACK || hd.st == D_CALL;
    for (i64 u = tb; u < t && hfly; ++u) hfly = hd.step(cf, fr.ex, fr.ey);
    put(hfly ? fr.pu(hd.x, hd.y) / 10000.0 : 0); put(hfly ? fr.pv(hd.x, hd.y) / 10000.0 : 0);
    put(hfly ? std::hypot(hd.x - fr.ox, hd.y - fr.oy) / 10000.0 : 2.0); put(hfly ? 1 : 0);
    double qx[9], qy[9];
    int qn = 0;
    if (hfly) {
        qx[0] = hd.x; qy[0] = hd.y; qn = 1;
        DP w = hd;
        for (int k = 1; k <= 8; ++k) { if (!w.step(cf, fr.ex, fr.ey)) break; qx[k] = w.x; qy[k] = w.y; qn = k + 1; }
    }
    const double hitR = double(cf.body_r + cf.dart_r);
    // ---- D. per move direction (17 x 5)
    for (int m = 0; m < NMOVE; ++m) {
        double tx = 0, ty = 0;
        if (m > 0) { fr.dirBin(m - 1, 16, tx, ty); tx *= double(cf.run_v); ty *= double(cf.run_v); }
        double x = fr.ox, y = fr.oy, vx = double(P.vx), vy = double(P.vy), md = 1e9, mk = 8, x4 = x, y4 = y;
        for (int k = 1; k <= 8; ++k) {
            double ddx = tx - vx, ddy = ty - vy, dl = std::hypot(ddx, ddy);
            if (dl > double(cf.acc)) { ddx *= double(cf.acc) / dl; ddy *= double(cf.acc) / dl; }
            vx += ddx; vy += ddy; x += vx; y += vy;
            if (k == 4) { x4 = x; y4 = y; }
            if (k < qn) { const double d = segDist(x, y, qx[k - 1], qy[k - 1], qx[k], qy[k]); if (d < md) { md = d; mk = k; } }
        }
        put(std::min(md, 3000.0) / 3000.0); put(double(mk) / 8.0);
        put(std::hypot(x4 - fr.ex, y4 - fr.ey) / 10000.0);
        put(mi.cdist(x4, y4) / 20.0); put(gl(groundLeftAt(cf, M, x4, y4, t + 4)));
    }
    // ---- E. per throw angle (45 x 3): hit coverage over 5 opponent hypotheses, first hit, free range
    {
        double hvx[5], hvy[5];
        const double rv = double(cf.run_v);
        double ovx = double(O.vx), ovy = double(O.vy), ol = std::hypot(ovx, ovy);
        if (ol > rv) { ovx *= rv / ol; ovy *= rv / ol; }
        hvx[0] = 0; hvy[0] = 0; hvx[1] = ovx; hvy[1] = ovy;
        hvx[2] = fr.vx * rv; hvy[2] = fr.vy * rv; hvx[3] = -fr.vx * rv; hvy[3] = -fr.vy * rv;
        hvx[4] = fr.ux * rv; hvy[4] = fr.uy * rv;
        const int pre = int(cf.throw_pre);
        for (int a = 0; a < NTHR; ++a) {
            double dx, dy; fr.dirDeg(THR_DEG[a], dx, dy);
            DP d; d.st = D_OUT; d.x = fr.ox; d.y = fr.oy; d.dx = dx; d.dy = dy; d.left = double(cf.range); d.age = 0;
            double px[25], py[25];
            int np = 1; px[0] = d.x; py[0] = d.y;
            for (int k = 1; k <= 24; ++k) { if (!d.step(cf, fr.ox, fr.oy)) break; px[k] = d.x; py[k] = d.y; np = k + 1; }
            int hits = 0, first = 99;
            for (int hy = 0; hy < 5; ++hy)
                for (int k = 1; k < np; ++k) {
                    const double s = double(k + pre);
                    const double ox = fr.ex + hvx[hy] * s, oy = fr.ey + hvy[hy] * s;
                    if (segDist(ox, oy, px[k - 1], py[k - 1], px[k], py[k]) <= hitR) { ++hits; first = std::min(first, k); break; }
                }
            put(hits / 5.0); put(first < 99 ? first / 24.0 : 1.2);
            put(ray(cf, M, fr.ox, fr.oy, dx, dy, t, double(cf.range)) / double(cf.range));
        }
    }
    // ---- F. per dash direction (16 x 4)
    {
        const double len = double(cf.dash_v * cf.dash_t);
        const i64 te = t + cf.dash_pre + cf.dash_t;
        for (int j = 0; j < NDASH; ++j) {
            double dx, dy; fr.dirBin(j, NDASH, dx, dy);
            const double x = fr.ox + dx * len, y = fr.oy + dy * len;
            put(std::min(rayNow[j], len + 1000) / (len + 1000));
            put(std::hypot(x - fr.ex, y - fr.ey) / 10000.0);
            put(gl(groundLeftAt(cf, M, x, y, te)));
            put(mi.cdist(x, y) / 20.0);
        }
    }
    if (n != NF) std::abort();
}

// Action -> labels (move, act, thr, mel, dash; -1 = not applicable).
inline void labels(const Action& a, const Player& P, const Frame& fr, int* lab) {
    const double ml = std::hypot(double(a.mx), double(a.my));
    lab[0] = ml < 300 ? 0 : 1 + fr.bin(double(a.mx), double(a.my), 16);
    const bool canAct = P.st == S_FREE || P.st == S_RECALL || P.st == S_DASH;
    lab[1] = canAct ? int(a.act) : -1;
    double ax = double(a.ax), ay = double(a.ay);
    if (ax == 0 && ay == 0) { ax = double(Game::icos_face(P.face)); ay = double(Game::isin_face(P.face)); }
    lab[2] = canAct && a.act == A_THROW ? thrBin(fr.angDeg(ax, ay)) : -1;
    lab[3] = canAct && a.act == A_MELEE ? fr.bin(ax, ay, NMEL) : -1;
    lab[4] = canAct && a.act == A_DASH ? fr.bin(ax, ay, NDASH) : -1;
}

inline void legalActs(const Config& cf, const Player& P, const Dart& MD, bool* legal) {
    for (int i = 0; i < NACT; ++i) legal[i] = i == 0;
    if (P.st == S_FREE) {
        legal[A_THROW] = MD.st == D_HAND; legal[A_MELEE] = true; legal[A_DASH] = P.cd == 0;
        legal[A_RECALL] = cf.recall && MD.st == D_GROUND;
    } else if (P.st == S_DASH) legal[A_MELEE] = cf.dash_slash != 0;
    else if (P.st == S_RECALL) legal[A_RECALL] = true;
}

// head indices -> engine action
inline Action toAction(const Frame& fr, int mv, int act, int thr, int mel, int dash) {
    Action a;
    auto set = [](double x, double y, i64& ox, i64& oy) { ox = i64(std::llround(x * 1000)); oy = i64(std::llround(y * 1000)); };
    double x, y;
    if (mv > 0) { fr.dirBin(mv - 1, 16, x, y); set(x, y, a.mx, a.my); }
    a.act = act;
    if (act == A_THROW) { fr.dirDeg(THR_DEG[thr], x, y); set(x, y, a.ax, a.ay); }
    if (act == A_MELEE) { fr.dirBin(mel, NMEL, x, y); set(x, y, a.ax, a.ay); }
    if (act == A_DASH) { fr.dirBin(dash, NDASH, x, y); set(x, y, a.ax, a.ay); }
    return a;
}

inline int argmaxMasked(const float* z, int n, const bool* ok) {
    int b = -1;
    for (int i = 0; i < n; ++i) if ((!ok || ok[i]) && (b < 0 || z[i] > z[b])) b = i;
    return b < 0 ? 0 : b;
}

// Logits -> action by argmax over legal choices (and over the safety masks when given).
inline Action decide(const Config& cf, const Player& P, const Dart& MD, const Frame& fr, const float* z,
                     const bool* okMove = nullptr, const bool* okDash = nullptr) {
    bool legal[NACT];
    legalActs(cf, P, MD, legal);
    if (okDash && legal[A_DASH]) { bool any = false; for (int i = 0; i < NDASH; ++i) any = any || okDash[i]; legal[A_DASH] = any; }
    const int mv = argmaxMasked(z + O_MOVE, NMOVE, okMove);
    int act = argmaxMasked(z + O_ACT, NACT, legal);
    if (P.st == S_RECALL && act == A_NONE) act = A_RECALL;
    return toAction(fr, mv, act, argmaxMasked(z + O_THR, NTHR, nullptr), argmaxMasked(z + O_MEL, NMEL, nullptr),
                    argmaxMasked(z + O_DASH, NDASH, okDash));
}

// Terrain safety (engine-exact, opponent removed): okMove[m] = holding move m 3 steps then stopping 3 keeps me alive;
// okDash[j] = dashing in direction j keeps me alive through the dash and 2 more steps. All-true when nothing is safe.
inline void safety(const GameInfo& gi, const Obs& o, const Frame& fr, bool* okMove, bool* okDash) {
    const int me = o.seat, op = 1 - me;
    Game base(gi, o);
    base.p[op].unknown = 1; base.p[op].alive = 1;
    base.d[op].st = D_GONE;
    const Player& P = o.me();
    bool any = false;
    for (int m = 0; m < NMOVE; ++m) {
        Game g = base;
        Action a[MAXP];
        if (m > 0) { double x, y; fr.dirBin(m - 1, 16, x, y); a[me].mx = i64(std::llround(x * 1000)); a[me].my = i64(std::llround(y * 1000)); }
        for (int s = 0; s < 6 && g.p[me].alive && !g.over; ++s) {
            if (s == 3) a[me].mx = a[me].my = 0;
            g.step(a);
        }
        okMove[m] = g.p[me].alive != 0;
        any = any || okMove[m];
    }
    if (!any) for (int m = 0; m < NMOVE; ++m) okMove[m] = true;
    for (int j = 0; j < NDASH; ++j) {
        okDash[j] = false;
        if (P.st != S_FREE || P.cd > 0) continue;
        Game g = base;
        Action a[MAXP];
        double x, y; fr.dirBin(j, NDASH, x, y);
        a[me].act = A_DASH; a[me].ax = i64(std::llround(x * 1000)); a[me].ay = i64(std::llround(y * 1000));
        const int H = int(gi.cfg.dash_pre + gi.cfg.dash_t + gi.cfg.dash_post) + 2;
        for (int s = 0; s < H && g.p[me].alive && !g.over; ++s) { g.step(a); a[me] = Action(); }
        okDash[j] = g.p[me].alive != 0;
    }
}

// ------------------------------------------------------------------ network
struct Lin { int r = 0, c = 0; std::vector<float> W, b; };
struct Net {
    int nf = 0, H = 0, K = 0, nout = 0;
    std::vector<float> mu, isd, gout;
    std::vector<std::vector<float>> g;
    Lin in, out;
    std::vector<Lin> blk;
    bool ok = false;
    static void matvec(const Lin& L, const float* x, float* y, bool add) {
        for (int o = 0; o < L.r; ++o) {
            const float* w = L.W.data() + size_t(o) * size_t(L.c);
            float s = L.b[size_t(o)];
            for (int i = 0; i < L.c; ++i) s += w[i] * x[i];
            y[o] = add ? y[o] + s : s;
        }
    }
    static void rmsRelu(const float* h, const float* gain, float* y, int n) {
        double ss = 0;
        for (int i = 0; i < n; ++i) ss += double(h[i]) * double(h[i]);
        const float r = float(1.0 / std::sqrt(ss / n + 1e-5));
        for (int i = 0; i < n; ++i) { const float v = h[i] * r * gain[i]; y[i] = v > 0 ? v : 0; }
    }
    void forward(const float* f, float* z) const {
        std::vector<float> x(static_cast<size_t>(nf)), h(static_cast<size_t>(H)), y(static_cast<size_t>(H));
        for (int i = 0; i < nf; ++i) x[size_t(i)] = (f[i] - mu[size_t(i)]) * isd[size_t(i)];
        matvec(in, x.data(), h.data(), false);
        for (int k = 0; k < K; ++k) { rmsRelu(h.data(), g[size_t(k)].data(), y.data(), H); matvec(blk[size_t(k)], y.data(), h.data(), true); }
        rmsRelu(h.data(), gout.data(), y.data(), H);
        matvec(out, y.data(), z, false);
    }
};

// 15-bit CJK chunks -> bytes
inline std::vector<uint8_t> unpackChars(const char* const* chunks) {
    std::vector<uint8_t> out;
    uint32_t acc = 0;
    int nb = 0;
    for (int c = 0; chunks[c]; ++c) {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(chunks[c]);
        while (*p) {
            const uint32_t cp = ((p[0] & 0x0Fu) << 12) | ((p[1] & 0x3Fu) << 6) | (p[2] & 0x3Fu);
            p += 3;
            acc |= (cp - 0x4E00u) << nb;
            nb += 15;
            while (nb >= 8) { out.push_back(uint8_t(acc & 255)); acc >>= 8; nb -= 8; }
        }
    }
    return out;
}

// Byte stream: "P2", u16 nf, H, K, nout; f32 mu[nf], isd[nf]; matrices (in, K blocks, out), each: u16 rows, cols,
// u8 levels, u16 freq[levels] (sum 4096), f32 scale[rows], bias[rows], u32 nbytes, rANS bytes; then f32 gains
// g[K][H] and gout[H].
inline bool decode(Net& net, const char* const* chunks) {
    const std::vector<uint8_t> b = unpackChars(chunks);
    size_t p = 0;
    auto need = [&](size_t k) { return p + k <= b.size(); };
    auto u8 = [&]() { return need(1) ? b[p++] : uint8_t(0); };
    auto u16 = [&]() { uint32_t v = u8(); v |= uint32_t(u8()) << 8; return v; };
    auto u32 = [&]() { uint32_t v = u16(); v |= u16() << 16; return v; };
    auto f32 = [&]() { const uint32_t u = u32(); float f; std::memcpy(&f, &u, 4); return f; };
    if (u8() != 'P' || u8() != '2') return net.ok = false;
    net.nf = int(u16()); net.H = int(u16()); net.K = int(u16()); net.nout = int(u16());
    net.mu.resize(size_t(net.nf)); net.isd.resize(size_t(net.nf));
    for (auto& v : net.mu) v = f32();
    for (auto& v : net.isd) v = f32();
    auto mat = [&](Lin& L) {
        L.r = int(u16()); L.c = int(u16());
        const int lev = int(u8());
        std::vector<uint32_t> freq(static_cast<size_t>(lev)), cum(static_cast<size_t>(lev) + 1, 0);
        for (int i = 0; i < lev; ++i) { freq[size_t(i)] = u16(); cum[size_t(i) + 1] = cum[size_t(i)] + freq[size_t(i)]; }
        std::vector<uint8_t> sym(4096, 0);
        for (int i = 0; i < lev; ++i) for (uint32_t s = cum[size_t(i)]; s < cum[size_t(i) + 1] && s < 4096; ++s) sym[s] = uint8_t(i);
        std::vector<float> sc(static_cast<size_t>(L.r));
        L.b.resize(size_t(L.r));
        for (auto& v : sc) v = f32();
        for (auto& v : L.b) v = f32();
        const size_t nb = u32();
        if (!need(nb) || nb < 4) { p = b.size() + 1; return; }
        const uint8_t* q = b.data() + p;
        const uint8_t* qe = q + nb;
        p += nb;
        uint32_t x = uint32_t(q[0]) | uint32_t(q[1]) << 8 | uint32_t(q[2]) << 16 | uint32_t(q[3]) << 24;
        q += 4;
        const int mid = (lev - 1) / 2;
        L.W.resize(size_t(L.r) * size_t(L.c));
        for (int o = 0; o < L.r; ++o)
            for (int i = 0; i < L.c; ++i) {
                const uint32_t slot = x & 4095u;
                const int s = sym[slot];
                x = freq[size_t(s)] * (x >> 12) + slot - cum[size_t(s)];
                while (x < (1u << 23) && q < qe) x = (x << 8) | *q++;
                L.W[size_t(o) * size_t(L.c) + size_t(i)] = sc[size_t(o)] * float(s - mid);
            }
    };
    mat(net.in);
    net.blk.resize(size_t(net.K));
    for (auto& L : net.blk) mat(L);
    mat(net.out);
    net.g.assign(size_t(net.K), std::vector<float>(size_t(net.H)));
    for (auto& gk : net.g) for (auto& v : gk) v = f32();
    net.gout.resize(size_t(net.H));
    for (auto& v : net.gout) v = f32();
    net.ok = p <= b.size() && net.in.c == net.nf && net.in.r == net.H && net.out.c == net.H && net.out.r == net.nout;
    return net.ok;
}
}  // namespace pnet2
