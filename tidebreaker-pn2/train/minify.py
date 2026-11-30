#!/usr/bin/env python3
"""Conservative C++ minifier: strips comments and redundant whitespace, never touches string / char
literals, keeps preprocessor directives on their own lines. python3 minify.py IN.cpp OUT.cpp"""
import sys, re

WORD = re.compile(r'[A-Za-z0-9_]')
GLUE = set('+-&|<>=/*%!^:.#')


def tokens(src):
    """yield (kind, text): kind in {'code', 'str', 'nl', 'ws'}; comments become 'ws'."""
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith('//', i):
            j = src.find('\n', i); j = n if j < 0 else j
            yield 'ws', ' '; i = j
        elif src.startswith('/*', i):
            j = src.find('*/', i + 2); j = n if j < 0 else j + 2
            yield 'ws', ' '; i = j
        elif c == '"' or c == "'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == '\\' else 1
            yield 'str', src[i:j + 1]; i = j + 1
        elif c == '\n':
            yield 'nl', '\n'; i += 1
        elif c in ' \t\r':
            j = i
            while j < n and src[j] in ' \t\r': j += 1
            yield 'ws', ' '; i = j
        else:
            yield 'code', c; i += 1


def minify(src):
    out = []          # finished lines: code chunks and preprocessor directives
    cur = ''          # current chunk
    pp = False        # inside a preprocessor directive
    pend = False      # whitespace seen since the last emitted character
    bol = True        # at the beginning of a physical line (only whitespace so far)
    Q = '"' + "'"
    for kind, t in tokens(src):
        if kind == 'nl':
            if pp and cur.endswith(chr(92)):
                cur = cur[:-1]; pend = True; continue      # line continuation inside a directive
            if pp:
                out.append(cur.strip()); cur = ''; pp = False
            pend = True; bol = True
            continue
        if kind == 'ws':
            pend = True; continue
        if kind == 'code' and t == '#' and bol and not pp:
            if cur.strip(): out.append(cur.strip())
            cur = ''; pp = True; pend = False
        bol = False
        if pend and cur:
            a, b = cur[-1], t[0]
            if pp or ((WORD.match(a) or a in Q) and (WORD.match(b) or b in Q)) or (a in GLUE and b in GLUE):
                cur += ' '
        cur += t; pend = False
    if cur.strip(): out.append(cur.strip())
    return chr(10).join(out) + chr(10)


if __name__ == '__main__':
    s = open(sys.argv[1], encoding='utf-8').read()
    m = minify(s)
    open(sys.argv[2], 'w', encoding='utf-8', newline='\n').write(m)
    print(f'{len(s)} -> {len(m)} chars')
