// shadow: DAgger labels. Re-simulates replays and, for every seat whose name starts with PREFIX, feeds the
// seat's observation stream to an expert bot binary (same protocol as the referee) and records the expert's
// action as the label for our features. The game itself follows the recorded actions.
// usage: shadow OUT.bin MAPSDIR EXPERT_BIN PREFIX REPLAY...      (rows in bcextract format; names table to stdout)
#include "dart.hpp"
#include "pnet2.hpp"
#include <array>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <csignal>
#include <cstring>
using namespace dart;

constexpr int ROW = pnet2::NF + 5 + 5;

struct Proc {
    pid_t pid = -1; FILE* in = nullptr; FILE* out = nullptr;
    bool start(const char* bin) {
        int a[2], b[2];
        if (pipe(a) || pipe(b)) return false;
        pid = fork();
        if (pid == 0) {
            dup2(a[0], 0); dup2(b[1], 1);
            close(a[0]); close(a[1]); close(b[0]); close(b[1]);
            execl(bin, bin, (char*)nullptr);
            _exit(127);
        }
        close(a[0]); close(b[1]);
        in = fdopen(a[1], "w"); out = fdopen(b[0], "r");
        return pid > 0;
    }
    void stop() {
        if (in) fclose(in);
        if (out) fclose(out);
        if (pid > 0) { kill(pid, SIGKILL); waitpid(pid, nullptr, 0); }
        in = out = nullptr; pid = -1;
    }
};

static int nameId(std::map<std::string, int>& m, const std::string& s) {
    auto it = m.find(s);
    if (it != m.end()) return it->second;
    const int id = int(m.size());
    m[s] = id;
    return id;
}

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: shadow OUT.bin MAPSDIR EXPERT PREFIX REPLAY...\n"); return 1; }
    signal(SIGPIPE, SIG_IGN);
    FILE* outf = fopen(argv[1], "wb");
    const std::string mapsdir = argv[2], expert = argv[3], prefix = argv[4];
    std::map<std::string, int> names, maps;
    std::map<std::string, std::pair<Map, pnet2::MapInfo>> mapCache;
    long long rows = 0, bad = 0;
    static float row[ROW];
    for (int gi = 5; gi < argc; ++gi) {
        std::ifstream f(argv[gi]);
        Config cf;
        u64 seed = 0;
        std::string mapname, line, pname[2];
        std::vector<std::array<Action, 2>> acts;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::istringstream is(line);
            std::string w;
            is >> w;
            if (w == "CFG") {
                std::string kv;
                while (is >> kv) { auto e = kv.find('='); if (e != std::string::npos) cf.set(kv.substr(0, e), kv.substr(e + 1)); }
            } else if (w == "SEED") is >> seed;
            else if (w == "MAPNAME") is >> mapname;
            else if (w == "PLAYER") { int k, tm; std::string nm; is >> k >> tm >> nm; if (k >= 0 && k < 2) pname[k] = nm; }
            else if (w == "A") {
                long long t; is >> t;
                std::array<Action, 2> a;
                for (int k = 0; k < 2; ++k) { std::string bar; is >> bar; is >> a[k].mx >> a[k].my >> a[k].act >> a[k].ax >> a[k].ay >> a[k].msg; }
                if ((long long)acts.size() <= t) acts.resize(size_t(t + 1));
                acts[size_t(t)] = a;
            }
        }
        if (acts.empty()) continue;
        auto mit = mapCache.find(mapname);
        if (mit == mapCache.end()) {
            std::ifstream mf(mapsdir + "/" + mapname + ".txt");
            std::stringstream ss; ss << mf.rdbuf();
            Map M;
            if (!parse_map(ss.str(), M).empty()) { fprintf(stderr, "bad map %s\n", mapname.c_str()); continue; }
            pnet2::MapInfo mi; mi.build(M);
            mit = mapCache.emplace(mapname, std::make_pair(M, mi)).first;
        }
        const Map& M = mit->second.first;
        const pnet2::MapInfo& mi = mit->second.second;
        const float mid = float(nameId(maps, mapname));
        for (int seat = 0; seat < 2; ++seat) {
            if (pname[seat].compare(0, prefix.size(), prefix) != 0) continue;
            Game g(cf, std::make_shared<const Map>(M), false, seed);
            Proc ex;
            if (!ex.start(expert.c_str())) { fprintf(stderr, "cannot start expert\n"); return 1; }
            const GameInfo info = g.info_for(seat, 10, 1000);
            const std::string hdr = protocol_header(info);
            fwrite(hdr.data(), 1, hdr.size(), ex.in);
            pnet2::Hist h;
            struct Pending { long long t; float f[pnet2::NF]; int lab[5]; };
            std::vector<Pending> pend;
            char buf[1100];
            bool alive = true;
            for (size_t t = 0; t < acts.size() && alive; ++t) {
                Obs o = g.observe(seat);
                h.put(o, cf.delay);
                if (!o.me().alive) break;
                const std::string st = protocol_step(o);
                fwrite(st.data(), 1, st.size(), ex.in); fflush(ex.in);
                if (!fgets(buf, sizeof buf, ex.out)) { alive = false; ++bad; break; }
                { size_t L = strlen(buf); while (L && (buf[L - 1] == 10 || buf[L - 1] == 13)) buf[--L] = 0; }
                const Action ea = parse_action(buf, cf);
                if (t >= 2 && ea.ok) {
                    Pending p; p.t = (long long)t;
                    pnet2::Frame fr;
                    pnet2::features(cf, M, mi, h, i64(t), p.f, fr);
                    pnet2::labels(ea, o.me(), fr, p.lab);
                    pend.push_back(p);
                }
                if (g.over) break;
                Action a[MAXP];
                a[0] = acts[t][0]; a[1] = acts[t][1];
                g.step(a);
            }
            ex.stop();
            const bool me = g.p[seat].alive, him = g.p[1 - seat].alive;
            const float res = me && !him ? 1.f : (!me && him ? 0.f : 0.5f);
            for (const Pending& p : pend) {
                std::copy(p.f, p.f + pnet2::NF, row);
                float* lab = row + pnet2::NF;
                for (int j = 0; j < 5; ++j) lab[j] = float(p.lab[j]);
                float* meta = lab + 5;
                meta[0] = float(gi - 5); meta[1] = float(p.t); meta[2] = float(nameId(names, pname[1 - seat]));
                meta[3] = mid; meta[4] = res;
                fwrite(row, sizeof(float), ROW, outf);
                ++rows;
            }
        }
    }
    fclose(outf);
    fprintf(stderr, "rows %lld, expert failures %lld\n", rows, bad);
    printf("{\"row\": %d, \"nf\": %d, \"names\": {", ROW, pnet2::NF);
    bool c = false;
    for (auto& kv : names) { printf("%s\"%s\": %d", c ? ", " : "", kv.first.c_str(), kv.second); c = true; }
    printf("}, \"maps\": {");
    c = false;
    for (auto& kv : maps) { printf("%s\"%s\": %d", c ? ", " : "", kv.first.c_str(), kv.second); c = true; }
    printf("}}\n");
}
