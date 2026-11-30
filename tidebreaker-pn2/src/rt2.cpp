// rt2: round-trip check for pnet2 weights: decode PNET2_W, forward rows of IN (float32 x nf), write OUT (float32 x nout)
#include "pnet2.hpp"
#include "pnet2_weights.hpp"
#include <chrono>
#include <cstdio>
int main(int argc, char** argv) {
    auto t0 = std::chrono::steady_clock::now();
    pnet2::Net net;
    const bool ok = pnet2::decode(net, PNET2_W);
    const double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "decode ok=%d nf=%d H=%d K=%d nout=%d in %.1f ms\n", ok, net.nf, net.H, net.K, net.nout, dms);
    FILE* fi = fopen(argv[1], "rb"); FILE* fo = fopen(argv[2], "wb");
    std::vector<float> x(static_cast<size_t>(net.nf)), z(static_cast<size_t>(net.nout));
    int n = 0; double us = 0;
    while (fread(x.data(), 4, x.size(), fi) == x.size()) {
        auto a = std::chrono::steady_clock::now();
        net.forward(x.data(), z.data());
        us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count(); ++n;
        fwrite(z.data(), 4, z.size(), fo);
    }
    fclose(fo);
    fprintf(stderr, "%d rows, forward %.1f us\n", n, us / std::max(1, n));
}
