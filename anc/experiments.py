"""Finite-size runs behind the figures on the affinity, the pulse angle, the test
models and the penalised model. Each block writes runs/<name>.npz; reduce.py then
turns runs/ into the files in data/. Seeds are fixed below.

    python experiments.py <block> ...      blocks: affinity theta test pinned

These are long runs (test took about 50 minutes and pinned about 27 minutes on one
core of a server). The saved results are in data/.
"""
import os
import sys
import time
import numpy as np
from engine import (Clean, gram, amplitude, energy, signs, words, walsh,
                    popcount, test_H0)

HERE = os.path.dirname(os.path.abspath(__file__))


def save(name, **kw):
    os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
    np.savez_compressed(os.path.join(HERE, 'runs', name + '.npz'), **kw)
    print(name, 'saved', flush=True)


# ---------------------------------------------------------------- affinity
def affinity():
    cs = np.round(np.arange(0, 2.5001, 0.1), 2)
    out = {}
    for m, n in ((10, 4000), (14, 1500), (18, 400)):
        rng = np.random.default_rng(100 + m)
        x = words(m).astype(float)
        a1 = np.zeros((n, len(cs)))
        r2 = np.zeros((n, len(cs)))
        pairs = np.array([(1 << i) | (1 << j) for i in range(m) for j in range(i + 1, m)])
        for k in range(n):
            E = np.einsum('xi,ij,xj->x', x, signs(m, rng), x)
            for l, c in enumerate(cs):
                J = c / np.sqrt(m) * E
                B = amplitude(J)
                hB = walsh(B, m) / 2 ** m
                # <B, L_i B> = sum_A hat B(A)^2 (-1)^{[i in A]}, averaged over i
                pc = popcount_cache(m)
                a1[k, l] = np.sum(hB ** 2 * (1 - 2 * pc / m))
                hw = walsh(B ** 2, m) / 2 ** m
                r2[k, l] = 1 / m + 2 / m ** 2 * np.sum(hw[pairs] ** 2)
        out[f'a1_{m}'] = a1.mean(0)
        out[f'a1se_{m}'] = a1.std(0, ddof=1) / np.sqrt(n)
        out[f'r2_{m}'] = r2.mean(0)
        out[f'r2se_{m}'] = r2.std(0, ddof=1) / np.sqrt(n)
        print('affinity m', m, flush=True)
        save('affinity', c=cs, **out)


_pc = {}


def popcount_cache(m):
    if m not in _pc:
        _pc[m] = popcount(m)
    return _pc[m]


# ---------------------------------------------------------------- test models
def switch(m, five):
    x = words(m)
    return (1 + x[:, 0] * x[:, 1]) / 2 if five else np.ones(2 ** m)


def F_of(cl, B, g):
    return gram(cl, B, g, ds=(0,))[0, 0].real


def leading(B, b, theta, m):
    """1/4 + <bB, f(T)B> with f(u) = 3/8 (1 - cos(theta u))."""
    hB = walsh(B, m) / 2 ** m
    hbB = walsh(b * B, m) / 2 ** m
    u = 1 - 2 * popcount_cache(m) / m
    return 0.25 + np.sum(hbB * hB * 0.375 * (1 - np.cos(theta * u)))


def theta():
    m, n = 14, 24
    thetas = np.linspace(0, 2 * np.pi, 49)
    b = switch(m, True)
    cl = Clean(test_H0(m, b, extra=2), np.pi * m ** 2 / 4, m)
    out = {'theta': thetas}
    for c in (0.6, 1.8):
        rng = np.random.default_rng(400 + int(10 * c))
        F = np.zeros((n, len(thetas)))
        for k in range(n):
            B = amplitude(c / np.sqrt(m) * energy(m, signs(m, rng)))
            F[k] = [F_of(cl, B, 3 * th / (2 * m)) for th in thetas]
        q = np.exp(-c ** 2 / 2)
        out[f'F_{int(10*c)}'] = F
        out[f'clean_{int(10*c)}'] = [F_of(cl, None, q * 3 * th / (2 * m)) for th in thetas]
        print('theta c', c, flush=True)
        save('theta', **out)


def test():
    th = np.pi / 2
    out = {}
    cs = (0.6, 1.0, 1.8)
    for m, n in ((5, 2000), (8, 2000), (11, 1200), (14, 500), (17, 120)):
        g = 3 * th / (2 * m)
        t = np.pi * m ** 2 / 4
        x = words(m).astype(float)
        for five in (False, True):
            b = switch(m, five)
            l_extra = 2
            cl = Clean(test_H0(m, b, extra=l_extra), t, m)
            rng = np.random.default_rng(500 + m)
            E = [np.einsum('xi,ij,xj->x', x, signs(m, rng), x) for _ in range(n)]
            F = np.zeros((len(cs), n))
            Fl = np.zeros((len(cs), n))
            C12 = np.zeros((len(cs), n))
            for i, c in enumerate(cs):
                for k in range(n):
                    B = amplitude(c / np.sqrt(m) * E[k])
                    F[i, k] = F_of(cl, B, g)
                    Fl[i, k] = leading(B, b, th, m)
                    C12[i, k] = np.mean(B ** 2 * x[:, 0] * x[:, 1])
                q = np.exp(-c ** 2 / 2)
                out[f'clean_{m}_{int(five)}_{int(10*c)}'] = F_of(cl, None, q * g)
            out[f'F_{m}_{int(five)}'] = F
            out[f'lead_{m}_{int(five)}'] = Fl
            out[f'C12_{m}_{int(five)}'] = C12
            print('test m', m, 'five', five, flush=True)
            save('test', c=np.array(cs), **out)


def pinned():
    k, l, c, th = 4, 4, 0.8, np.pi / 2
    m, n = k + 3 * l, 500
    x = words(m)
    b = (1 + x[:, k - 1]) / 2
    pen = m ** 2 * (((1 - x[:, :k // 2]) / 2).sum(1)
                    + ((1 - x[:, k // 2:k - 1] * x[:, k - 1:k]) / 2).sum(1))
    g = 3 * th / (2 * m)
    for name, penalty in (('pinned', pen), ('free', None)):
        cl = Clean(test_H0(m, b, extra=k, penalty=penalty), np.pi * m ** 2 / 4, m)
        rng = np.random.default_rng(600)
        F, w = np.zeros(n), np.zeros(n)
        xf = x.astype(float)
        for i in range(n):
            B = amplitude(c / np.sqrt(m) * np.einsum('xi,ij,xj->x', xf, signs(m, rng), xf))
            F[i] = F_of(cl, B, g)
            dens = B ** 2 * cl.p
            w[i] = dens[(x[:, :k] == 1).all(1)].sum() / dens.sum()
            if i % 100 == 99:
                print(name, i + 1, flush=True)
                save('pinned_' + name, F=F[:i + 1], w=w[:i + 1], m=m, k=k, c=c)
        save('pinned_' + name, F=F, w=w, m=m, k=k, c=c)


if __name__ == '__main__':
    for block in sys.argv[1:]:
        t0 = time.time()
        globals()[block]()
        print(block, 'done in', round(time.time() - t0), 's', flush=True)
