#!/usr/bin/env python3
"""Bundle pbot2.cpp + pnet2.hpp + a weights header into one submission file. python3 pbundle2.py SRC_DIR WEIGHTS.hpp OUT.cpp"""
import sys, os
src, wts, out = sys.argv[1:4]
rd = lambda p: open(p, encoding='utf-8').read().replace('#pragma once\n', '')
text = rd(os.path.join(src, 'pbot2.cpp')).replace('#include "pnet2.hpp"\n', rd(os.path.join(src, 'pnet2.hpp')) + '\n')
text = text.replace('#include "pnet2_weights.hpp"\n', rd(wts) + '\n')
open(out, 'w', encoding='utf-8', newline='\n').write(text)
sup = sum(1 for c in text if ord(c) > 0xFFFF)
print(f'{out}: {len(text)} chars, {len(text) + sup} UTF-16 units, {len(text.encode("utf-8"))} bytes')
