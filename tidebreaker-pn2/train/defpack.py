#!/usr/bin/env python3
"""#define-based token compression for an already minified C++ submission.
python3 defpack.py IN.cpp OUT.cpp [--max-n 8]

Repeatedly replaces the token sequence with the largest net saving by a short object-like macro, counting the
cost of its "#define" line. Macro names are drawn only from identifiers that never occur in the input. All
#include lines move to the top and the #define block goes right after them, so dart.hpp and the standard headers
are untouched. String / char literals (with u8 / u / U / L prefixes) and preprocessor lines are never rewritten,
and n-grams never cross a preprocessor line. The token stream after macro expansion equals the input's, so
compiling both must give the same binary."""
import argparse, collections, re, string, sys

NL = chr(10)
WORD = re.compile(r'[A-Za-z0-9_]')
GLUE = set('+-&|<>=/*%!^:.#')
QUOTE = '"' + "'"
PUNCT3 = ['<<=', '>>=', '...', '->*']
PUNCT2 = ['::', '->', '<<', '>>', '<=', '>=', '==', '!=', '&&', '||', '++', '--', '+=', '-=', '*=', '/=', '%=',
          '&=', '|=', '^=', '.*']
IDENT = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
NUM = re.compile(r'\.?[0-9](?:[eEpP][+-]|[A-Za-z0-9_.\'])*')


def lex(line):
    """tokens of one code line (no comments, already minified)"""
    out, i, n = [], 0, len(line)
    while i < n:
        c = line[i]
        if c == ' ':
            i += 1; continue
        m = IDENT.match(line, i)
        if m:
            j = m.end()
            if m.group() in ('u8', 'u', 'U', 'L', 'R') and j < n and line[j] in QUOTE:   # prefixed literal
                q = line[j]; k = j + 1
                while k < n and line[k] != q: k += 2 if line[k] == '\\' else 1
                out.append(line[i:k + 1]); i = k + 1; continue
            out.append(m.group()); i = j; continue
        m = NUM.match(line, i)
        if m and (c.isdigit() or (c == '.' and i + 1 < n and line[i + 1].isdigit())):
            out.append(m.group()); i = m.end(); continue
        if c in QUOTE:
            k = i + 1
            while k < n and line[k] != c: k += 2 if line[k] == '\\' else 1
            out.append(line[i:k + 1]); i = k + 1; continue
        for p in PUNCT3 + PUNCT2:
            if line.startswith(p, i): out.append(p); i += len(p); break
        else:
            out.append(c); i += 1
    return out


def join(toks):
    s = ''
    for t in toks:
        if s:
            a, b = s[-1], t[0]
            if ((WORD.match(a) or a in QUOTE) and (WORD.match(b) or b in QUOTE)) or (a in GLUE and b in GLUE): s += ' '
        s += t
    return s


KEYWORDS = set('''alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t char32_t class
compl concept const consteval constexpr constinit const_cast continue co_await co_return co_yield decltype default delete do
double dynamic_cast else enum explicit export extern false float for friend goto if inline int long mutable namespace new
noexcept not not_eq nullptr operator or or_eq private protected public register reinterpret_cast requires return short signed
sizeof static static_assert static_cast struct switch template this thread_local throw true try typedef typeid typename union
unsigned using virtual void volatile wchar_t while xor xor_eq main std'''.split())


def names(used):
    """short identifiers that never occur in the input (nor keywords / all-caps macro-like names), shortest first"""
    used = set(used) | KEYWORDS
    first = string.ascii_letters
    rest = string.ascii_letters + string.digits
    ok = lambda s: s not in used and not (len(s) > 1 and s.upper() == s)
    for c in first:
        if ok(c): yield c
    for c in first:
        for d in rest:
            if ok(c + d): yield c + d
    for c in first:
        for d in rest:
            for e in rest:
                if ok(c + d + e): yield c + d + e


def external_idents(incl, workdir):
    """identifiers and macro names visible from the #include lines (std headers + dart.hpp), via g++ -E / -dM"""
    import os, subprocess, tempfile
    probe = os.path.join(workdir, '_defpack_probe.cpp')
    open(probe, 'w').write(NL.join(incl) + NL)
    ext = set()
    for extra in (['-E', '-P'], ['-E', '-dM']):
        r = subprocess.run(['g++', '-std=c++17', *extra, probe, '-I', workdir], capture_output=True, text=True)
        if r.returncode: raise SystemExit('g++ -E failed: ' + r.stderr[:500])
        ext.update(IDENT.findall(r.stdout))
    os.remove(probe)
    return ext


def rename(src, workdir, verbose=False):
    """globally rename identifiers that exist only in our code (not in std headers, dart.hpp or their macros) to
    short fresh names, most frequent first"""
    lines = [l for l in src.split(NL) if l.strip()]
    incl = [l for l in lines if l.startswith('#include')]
    ext = external_idents(incl, workdir) | KEYWORDS
    toks = [lex(l) if not l.startswith('#') else None for l in lines]
    ppids = set(i for l in lines if l.startswith('#') for i in IDENT.findall(l))
    cnt = collections.Counter(t for tl in toks if tl for t in tl if IDENT.fullmatch(t))
    allids = set(cnt) | ppids | ext
    gen = names(allids)
    mapping = {}
    for idt, c in cnt.most_common():
        if idt in ext or idt in ppids or len(idt) <= 1: continue
        nm = next(gen)
        if len(nm) >= len(idt): continue
        mapping[idt] = nm
    out = []
    for l, tl in zip(lines, toks):
        out.append(l if tl is None else join([mapping.get(t, t) for t in tl]))
    if verbose: print(f'renamed {len(mapping)} identifiers: ' + ', '.join(f'{k}->{v}' for k, v in list(mapping.items())[:25]), file=sys.stderr)
    return NL.join(out) + NL, mapping


def pack(src, max_n=8, verbose=False, avoid=()):
    lines = [l for l in src.split('\n') if l.strip()]
    incl, segs = [], []                 # segs: list of ('pp', line) or ('code', [tokens])
    for l in lines:
        if l.startswith('#include'):
            if l not in incl: incl.append(l)
        elif l.startswith('#pragma once'):
            continue
        elif l.startswith('#'):
            segs.append(('pp', l))
        else:
            segs.append(('code', lex(l)))
    used = set()
    for k, v in segs:
        used.update(IDENT.findall(v if k == 'pp' else ' '.join(t for t in v if t[0] not in QUOTE and not t.startswith(('u8"', 'u"', 'U"', 'L"', 'R"')))))
    for f in avoid: used.update(IDENT.findall(open(f, encoding='utf-8', errors='ignore').read()))
    namegen = names(used)
    macros = []                          # (name, body tokens)
    name = next(namegen)
    while True:
        cnt = collections.Counter()
        for k, v in segs:
            if k != 'code': continue
            for n in range(1, max_n + 1):
                for i in range(len(v) - n + 1):
                    seq = tuple(v[i:i + n])
                    if any(t[0] in QUOTE or t[0] == '#' or t.startswith(('u8"', 'u"', 'U"', 'L"')) for t in seq): continue
                    cnt[seq] += 1
        best, bsave = None, 0
        for seq, c in cnt.items():
            if c < 2: continue
            body = join(seq)
            if len(body) <= len(name): continue
            save = c * (len(body) - len(name)) - (len('#define ') + len(name) + 1 + len(body) + 1)
            if save > bsave: best, bsave = seq, save
        if best is None: break
        n = len(best); hits = 0
        for si, (k, v) in enumerate(segs):
            if k != 'code': continue
            out, i = [], 0
            while i < len(v):
                if tuple(v[i:i + n]) == best: out.append(name); i += n; hits += 1
                else: out.append(v[i]); i += 1
            segs[si] = (k, out)
        macros.append((name, list(best)))
        if verbose: print(f'{name:4s} x{hits:4d} save~{bsave:5d}  {join(best)[:70]}', file=sys.stderr)
        name = next(namegen)
    out = incl + [f'#define {nm} {join(body)}' for nm, body in macros]
    code = []
    for k, v in segs:
        if k == 'pp':
            if code: out.append(join(code)); code = []
            out.append(v)
        else:
            code += v
    if code: out.append(join(code))
    return '\n'.join(out) + '\n', macros


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--max-n', type=int, default=8); ap.add_argument('-v', action='store_true'); ap.add_argument('--avoid', nargs='*', default=[]); ap.add_argument('--rename', action='store_true'); ap.add_argument('--merge-weights', action='store_true')
    a = ap.parse_args()
    s = open(a.inp, encoding='utf-8').read()
    import os
    t = s
    if a.rename: t, mp = rename(s, os.path.dirname(os.path.abspath(a.inp)), a.v)
    if a.merge_weights:
        # weight chunk arrays {u8"..",u8"..",...,nullptr} are read as one concatenated stream: merge neighbouring
        # literals whose contents are all CJK weight characters (U+4E00..) into chunks of at most 60000 chars
        WL = re.compile('u8"([一-￿]*)"(?:,u8"([一-￿]*)")+')
        def merge(m):
            parts = re.findall('u8"([一-￿]*)"', m.group(0)); out, cur = [], ''
            for p in parts:
                if len(cur) + len(p) > 60000 and cur: out.append(cur); cur = ''
                cur += p
            out.append(cur)
            return ','.join(f'u8"{c}"' for c in out)
        t = WL.sub(merge, t)
    r, macros = pack(t, a.max_n, a.v, a.avoid)
    open(a.out, 'w', encoding='utf-8', newline='\n').write(r)
    code_in = sum(len(t) for t in re.split(r'u8"[^"]*"', s))
    code_out = sum(len(t) for t in re.split(r'u8"[^"]*"', r))
    print(f'{len(s)} -> {len(r)} chars ({len(macros)} macros); code outside string literals {code_in} -> {code_out}')
