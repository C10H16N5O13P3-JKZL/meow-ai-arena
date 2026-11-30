// rlenv2: batched environment for PPO with policy net v2 features (C API for ctypes).
// Envs [0, n_ext) are games against external bot processes (referee protocol over pipes; the bot is drawn per game
// from a weighted list and sits in a random seat); envs [n_ext, n) are self-play (both seats are agents).
// build: g++ -std=c++17 -O2 -fopenmp -shared -fPIC -o librlenv2.so rlenv2.cpp
#include "dart.hpp"
#include "pnet2.hpp"
#include <csignal>
#include <fcntl.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <spawn.h>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
extern char** environ;
using namespace dart;

namespace {
struct Proc {
    pid_t pid = -1; FILE* in = nullptr; FILE* out = nullptr;
    bool start(const std::string& bin) {
        int a[2], b[2];
        if (pipe(a) || pipe(b)) return false;
        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_adddup2(&fa, a[0], 0);
        posix_spawn_file_actions_adddup2(&fa, b[1], 1);
        posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
        posix_spawn_file_actions_addclose(&fa, a[1]);
        posix_spawn_file_actions_addclose(&fa, b[0]);
        char* argv[] = {const_cast<char*>(bin.c_str()), nullptr};
        const int rc = posix_spawn(&pid, bin.c_str(), &fa, nullptr, argv, environ);
        posix_spawn_file_actions_destroy(&fa);
        close(a[0]); close(b[1]);
        if (rc != 0) { close(a[1]); close(b[0]); pid = -1; return false; }
        in = fdopen(a[1], "w"); out = fdopen(b[0], "r");
        return true;
    }
    void stop() {
        if (in) fclose(in);
        if (out) fclose(out);
        if (pid > 0) { kill(pid, SIGKILL); waitpid(pid, nullptr, 0); }
        in = out = nullptr; pid = -1;
    }
};
struct MapEntry { std::shared_ptr<const Map> M; pnet2::MapInfo mi; };
struct Env {
    std::unique_ptr<Game> g;
    pnet2::Hist h[2];
    pnet2::Frame fr[2];
    int map = 0, extSeat = -1, extBot = -1;
    bool extDead = false;
    Proc proc;
};
struct World {
    Config cf;
    std::vector<MapEntry> maps;
    std::vector<Env> envs;
    std::vector<std::string> bins;
    std::vector<double> cumw;
    int nExt = 0;
    u64 seed = 1, games = 0;
    std::mt19937_64 rng;
    void reset(int i) {
        Env& e = envs[size_t(i)];
        e.map = int(rng() % maps.size());
        const u64 s = seed * 1000003ull + games * 7919ull + 1;
        ++games;
        e.g = std::make_unique<Game>(cf, maps[size_t(e.map)].M, false, s);
        e.h[0] = pnet2::Hist(); e.h[1] = pnet2::Hist();
        if (i < nExt) {
            e.proc.stop();
            const double r = std::uniform_real_distribution<double>(0, cumw.back())(rng);
            e.extBot = int(std::lower_bound(cumw.begin(), cumw.end(), r) - cumw.begin());
            e.extSeat = int(rng() & 1);
            e.extDead = !e.proc.start(bins[size_t(e.extBot)]);
            if (!e.extDead) {
                const std::string hdr = protocol_header(e.g->info_for(e.extSeat, 10, 1000));
                if (fwrite(hdr.data(), 1, hdr.size(), e.proc.in) != hdr.size()) e.extDead = true;
            }
        }
    }
};
}  // namespace

extern "C" {
int env2_nf() { return pnet2::NF; }
int env2_npol() { return pnet2::NPOL; }

void* env2_create(int n, int nExt, const char* mapsdir, const char* maplist, const char* bins, const char* weights,
                  unsigned long long seed) {
    signal(SIGPIPE, SIG_IGN);
    auto* w = new World();
    w->cf.select_mode(0);
    w->seed = seed; w->rng.seed(seed);
    std::stringstream ml(maplist);
    std::string name;
    while (std::getline(ml, name, ',')) {
        std::ifstream mf(std::string(mapsdir) + "/" + name + ".txt");
        std::stringstream ss; ss << mf.rdbuf();
        auto M = std::make_shared<Map>();
        if (!parse_map(ss.str(), *M).empty()) continue;
        MapEntry e; e.M = M; e.mi.build(*M);
        w->maps.push_back(e);
    }
    std::stringstream bs(bins ? bins : ""), ws(weights ? weights : "");
    std::string b, x;
    double acc = 0;
    while (std::getline(bs, b, ',')) {
        double wt = 1;
        if (std::getline(ws, x, ',')) wt = std::atof(x.c_str());
        w->bins.push_back(b); acc += wt; w->cumw.push_back(acc);
    }
    w->nExt = w->bins.empty() ? 0 : nExt;
    w->envs.resize(size_t(n));
    for (int i = 0; i < n; ++i) w->reset(i);
    return w;
}
void env2_destroy(void* p) {
    World* w = static_cast<World*>(p);
    for (auto& e : w->envs) e.proc.stop();
    delete w;
}

// obs[n][2][NF], legal[n][2][NACT], agent[n][2] (1 = seat played by the learner), ext[n] = external bot index or -1,
// safe[n][2][NMOVE + NDASH] = engine terrain-safety masks for moves and dash directions (pnet2::safety)
void env2_observe(void* p, float* obs, unsigned char* legal, unsigned char* agent, int* ext, unsigned char* safe) {
    World& w = *static_cast<World*>(p);
    const int n = int(w.envs.size());
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n; ++i) {
        Env& e = w.envs[size_t(i)];
        ext[i] = i < w.nExt ? e.extBot : -1;
        for (int k = 0; k < 2; ++k) {
            float* f = obs + (size_t(i) * 2 + size_t(k)) * pnet2::NF;
            unsigned char* lg = legal + (size_t(i) * 2 + size_t(k)) * pnet2::NACT;
            unsigned char* sf = safe + (size_t(i) * 2 + size_t(k)) * (pnet2::NMOVE + pnet2::NDASH);
            for (int j = 0; j < pnet2::NMOVE + pnet2::NDASH; ++j) sf[j] = 1;
            Obs o = e.g->observe(k);
            const bool isExt = i < w.nExt && k == e.extSeat;
            agent[2 * i + k] = isExt ? 0 : 1;
            if (isExt) {
                if (!e.extDead) {
                    const std::string st = protocol_step(o);
                    if (fwrite(st.data(), 1, st.size(), e.proc.in) != st.size() || fflush(e.proc.in) != 0) e.extDead = true;
                }
                std::fill(f, f + pnet2::NF, 0.f);
                for (int j = 0; j < pnet2::NACT; ++j) lg[j] = j == 0;
                continue;
            }
            e.h[k].put(o, w.cf.delay);
            for (int j = 0; j < pnet2::NACT; ++j) lg[j] = j == 0;
            if (!o.me().alive) { std::fill(f, f + pnet2::NF, 0.f); continue; }
            pnet2::features(w.cf, *w.maps[size_t(e.map)].M, w.maps[size_t(e.map)].mi, e.h[k], o.t, f, e.fr[k]);
            bool l[pnet2::NACT], okM[pnet2::NMOVE], okD[pnet2::NDASH];
            pnet2::legalActs(w.cf, o.me(), o.my_dart(), l);
            const GameInfo gi = e.g->info_for(k, 10, 1000);
            pnet2::safety(gi, o, e.fr[k], okM, okD);
            bool anyD = false;
            for (int j = 0; j < pnet2::NDASH; ++j) anyD = anyD || okD[j];
            if (!anyD) l[A_DASH] = false;
            for (int j = 0; j < pnet2::NACT; ++j) lg[j] = l[j];
            for (int j = 0; j < pnet2::NMOVE; ++j) sf[j] = okM[j];
            for (int j = 0; j < pnet2::NDASH; ++j) sf[pnet2::NMOVE + j] = okD[j] || !anyD;
        }
    }
}

// acts[n][2][5] = move, act, thr, mel, dash (ignored for external seats). rew[n][2] = +1 / -1 / 0 at game end.
// done[n] = 1 when the game ended (the env restarts). info[n] = steps of the finished game.
void env2_step(void* p, const int* acts, float* rew, unsigned char* done, int* info) {
    World& w = *static_cast<World*>(p);
    const int n = int(w.envs.size());
    std::vector<char> fin(size_t(n), 0);
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n; ++i) {
        Env& e = w.envs[size_t(i)];
        Action a[MAXP];
        for (int k = 0; k < 2; ++k) {
            if (i < w.nExt && k == e.extSeat) {
                char buf[1100];
                if (!e.extDead && fgets(buf, sizeof buf, e.proc.out)) {
                    size_t L = strlen(buf);
                    while (L && (buf[L - 1] == 10 || buf[L - 1] == 13)) buf[--L] = 0;
                    Action x = parse_action(buf, w.cf);
                    if (x.ok) a[k] = x;
                } else e.extDead = true;
                continue;
            }
            const int* ac = acts + (size_t(i) * 2 + size_t(k)) * 5;
            a[k] = pnet2::toAction(e.fr[k], ac[0], ac[1], ac[2], ac[3], ac[4]);
        }
        e.g->step(a);
        rew[2 * i] = rew[2 * i + 1] = 0;
        done[i] = 0;
        info[i] = int(e.g->t);
        if (e.g->over) {
            const bool a0 = e.g->p[0].alive, a1 = e.g->p[1].alive;
            const float r = a0 && !a1 ? 1.f : (!a0 && a1 ? -1.f : 0.f);
            rew[2 * i] = r; rew[2 * i + 1] = -r;
            done[i] = 1; fin[size_t(i)] = 1;
        }
    }
    for (int i = 0; i < n; ++i)
        if (fin[size_t(i)]) w.reset(i);
}
}
