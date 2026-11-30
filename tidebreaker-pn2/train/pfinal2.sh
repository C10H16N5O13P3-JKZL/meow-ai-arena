#!/bin/bash
# usage: pfinal2.sh TAG WEIGHTS.hpp
# Bundles ../src/pbot2.cpp + ../src/pnet2.hpp + WEIGHTS.hpp into one file, minifies it (DEFPACK=1 also runs defpack.py),
# checks the size limits and compiles it alone next to dart.hpp with the ladder flags.
# Output: ${OUT:-pkg}/TAG/clean/player.cpp. dart.hpp: $DART_HPP, default ../../boomerang-team/rank-kit/dart.hpp.
set -e
S=$(cd "$(dirname "$0")" && pwd); SRC=$S/../src
DART=${DART_HPP:-$S/../../boomerang-team/rank-kit/dart.hpp}
O=${OUT:-pkg}/$1; mkdir -p $O/clean
python3 $S/pbundle2.py $SRC $2 $O/full.cpp
python3 $S/minify.py $O/full.cpp $O/clean/player.cpp
if [ -n "$DEFPACK" ]; then cp $O/clean/player.cpp $O/min.cpp; python3 $S/defpack.py $O/min.cpp $O/clean/player.cpp --avoid $DART --rename --merge-weights; fi
cp $DART $O/clean/
python3 - $O/clean/player.cpp <<'E'
import sys; s = open(sys.argv[1], encoding='utf-8').read(); b = len(s.encode('utf-8')); sup = sum(1 for c in s if ord(c) > 0xFFFF)
print(f'player.cpp: {len(s)} chars, {len(s) + sup} UTF-16 units (limit 262144: {"OK" if len(s) + sup <= 262144 else "OVER"}), {b} bytes (limit 1048576: {"OK" if b <= 1048576 else "OVER"})')
E
cd $O/clean
g++ -std=c++17 -O2 -static -s -ftemplate-depth=128 -fconstexpr-depth=128 -fconstexpr-ops-limit=10000000 -fmax-errors=20 -fno-diagnostics-show-caret -Werror=return-type player.cpp -o player
sha256sum player.cpp
