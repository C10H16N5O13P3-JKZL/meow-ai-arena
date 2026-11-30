// pbot2: policy network v2 bot. Features, action coding and the network come from pnet2.hpp, weights from
// pnet2_weights.hpp (model2.export: low-bit levels + rANS, 15 bits per CJK character).
#include "dart.hpp"
#include "pnet2.hpp"
#include "pnet2_weights.hpp"
using namespace dart;

struct PBot2 {
    pnet2::Hist h;
    pnet2::MapInfo mi;
    pnet2::Net net;
    void init(const GameInfo& gi) {
        mi.build(gi.M());
        pnet2::decode(net, PNET2_W);
        net.ok = net.ok && net.nf == pnet2::NF && net.nout >= pnet2::NPOL;
    }
    Action decide(const Obs& o) {
        const GameInfo& gi = info();
        h.put(o, gi.cfg.delay);
        if (!net.ok || !o.me().alive) return Action();
        float f[pnet2::NF];
        std::vector<float> z(static_cast<size_t>(net.nout));
        pnet2::Frame fr;
        pnet2::features(gi.cfg, gi.M(), mi, h, o.t, f, fr);
        net.forward(f, z.data());
        bool okMove[pnet2::NMOVE], okDash[pnet2::NDASH];
        pnet2::safety(gi, o, fr, okMove, okDash);
        return pnet2::decide(gi.cfg, o.me(), o.my_dart(), fr, z.data(), okMove, okDash);
    }
};
DART_MAIN(PBot2)
