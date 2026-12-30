def var(d, p):
    v = 0
    for n in range(10):
        a = d[p]
        p += 1
        v |= (a & 127) << (7 * n)
        if a < 128:
            return v, p
    raise ValueError


def fields(d, lo, hi):
    p = lo
    while p < hi:
        t, p = var(d, p)
        a = p
        k = t & 7
        if k == 0:
            _, p = var(d, p)
        elif k == 1:
            p += 8
        elif k == 2:
            n, p = var(d, p)
            a = p
            p += n
        elif k == 5:
            p += 4
        else:
            raise ValueError
        assert p <= hi
        yield t >> 3, a, p


def graph(d):
    g = next((s, e) for f, s, e in fields(d, 0, len(d)) if f == 7)
    nodes = []
    weights = {}
    for j, a, b in fields(d, *g):
        if j == 1:
            name, op = "", ""
            inputs = []
            outputs = []
            attrs = {}
            for f, s, e in fields(d, a, b):
                if f == 4:
                    op = d[s:e].decode()
                if f == 1:
                    inputs.append(d[s:e].decode())
                if f == 2:
                    outputs.append(d[s:e].decode())
                if f == 3:
                    name = d[s:e].decode()
                if f == 5:
                    tag = ""
                    for k, l, h in fields(d, s, e):
                        if k == 1:
                            tag = d[l:h].decode()
                        if k in (3, 8):
                            attrs.setdefault(tag, []).append(var(d, l)[0])
            nodes.append((name, op, inputs, outputs, attrs))
        if j == 5:
            dims = []
            key = None
            for f, s, e in fields(d, a, b):
                if f == 8:
                    key = d[s:e].decode()
                if f == 1:
                    dims.append(var(d, s)[0])
            weights[key] = dims
    return nodes, weights
