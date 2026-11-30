// bcextract: replays -> imitation rows for the policy net (pnet2.hpp).
// usage: bcextract OUT.bin MAPSDIR TARGET REPLAY...   (TARGET = player name to imitate, or '*' for every seat)
// Row = float32[ROW]: features[NF], move, act, thr, mel, dash (class or -1), game, t, opp_id, map_id, result
// result = 1 win / 0 loss / 0.5 otherwise, from this seat's point of view. Prints the name table to stdout.
#include "dart.hpp"
#include "pnet2.hpp"
#include <array>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
using namespace dart;

constexpr int ROW = pnet2::NF + 5 + 5;

static int nameId(std::map<std::string, int>& m, const std::string& s) {
    auto it = m.find(s);
    if (it != m.end()) return it->second;
    const int id = int(m.size());
    m[s] = id;
    return id;
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: bcextract OUT.bin MAPSDIR TARGET REPLAY...\n"); return 1; }
    FILE* out = fopen(argv[1], "wb");
    const std::string mapsdir = argv[2], target = argv[3];
    std::map<std::string, int> names, maps;
    std::map<std::string, std::pair<Map, pnet2::MapInfo>> mapCache;
    long long rows = 0;
    static float row[ROW];
    for (int gi = 4; gi < argc; ++gi) {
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
        bool want[2];
        for (int k = 0; k < 2; ++k) want[k] = target == "*" || pname[k] == target;
        if (!want[0] && !want[1]) continue;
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
        Game g(cf, std::make_shared<const Map>(M), false, seed);
        pnet2::Hist h[2];
        struct Pending { int seat; long long t; float f[pnet2::NF]; int lab[5]; };
        std::vector<Pending> pend;
        for (size_t t = 0; t < acts.size(); ++t) {
            for (int k = 0; k < 2; ++k) {
                Obs o = g.observe(k);
                h[k].put(o, cf.delay);
                if (!want[k] || !o.me().alive || t < 2) continue;
                Pending p; p.seat = k; p.t = (long long)t;
                pnet2::Frame fr;
                pnet2::features(cf, M, mi, h[k], i64(t), p.f, fr);
                pnet2::labels(acts[t][size_t(k)], o.me(), fr, p.lab);
                pend.push_back(p);
            }
            if (g.over) break;
            Action a[MAXP];
            a[0] = acts[t][0]; a[1] = acts[t][1];
            g.step(a);
        }
        float res[2];
        for (int k = 0; k < 2; ++k) {
            const bool me = g.p[k].alive, him = g.p[1 - k].alive;
            res[k] = me && !him ? 1.f : (!me && him ? 0.f : 0.5f);
        }
        const float mid = float(nameId(maps, mapname));
        for (const Pending& p : pend) {
            std::copy(p.f, p.f + pnet2::NF, row);
            float* lab = row + pnet2::NF;
            for (int j = 0; j < 5; ++j) lab[j] = float(p.lab[j]);
            float* meta = lab + 5;
            meta[0] = float(gi - 4); meta[1] = float(p.t); meta[2] = float(nameId(names, pname[1 - p.seat]));
            meta[3] = mid; meta[4] = res[p.seat];
            fwrite(row, sizeof(float), ROW, out);
            ++rows;
        }
    }
    fclose(out);
    fprintf(stderr, "rows %lld\n", rows);
    printf("{\"row\": %d, \"nf\": %d, \"names\": {", ROW, pnet2::NF);
    bool c = false;
    for (auto& kv : names) { printf("%s\"%s\": %d", c ? ", " : "", kv.first.c_str(), kv.second); c = true; }
    printf("}, \"maps\": {");
    c = false;
    for (auto& kv : maps) { printf("%s\"%s\": %d", c ? ", " : "", kv.first.c_str(), kv.second); c = true; }
    printf("}}\n");
}
