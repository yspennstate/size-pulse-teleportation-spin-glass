"""Runs behind the calibration and trace-distance figures, for the core
Hamiltonian with a noncommuting term. Writes runs/rescale2.npz and
runs/distance2.npz.

H0(x) = (1/m^2) [ sum_j D_j sum_{i in G_j} x_i + K ],  t = pi m^2 / 4,
g = 3 theta / (2 m) with theta = pi/2.  K is a fixed Hermitian matrix of norm
one on the two core qubits (seed 7), not commuting with D_X, D_Z.

    python experiments2.py rescale2 distance2

distance2 took about 23 minutes on one core of a server. The saved results are
in data/.
"""
import sys
import time
import numpy as np
from engine import Clean, gram, amplitude, signs, words, test_H0
from experiments import save

THETA = np.pi / 2


def core_K():
    rng = np.random.default_rng(7)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    a = (a + a.conj().T) / 2
    return a / np.linalg.norm(a, 2)


def clean_part(m):
    H = test_H0(m, np.ones(2 ** m), extra=2) + core_K()[None] / m ** 2
    return Clean(H, np.pi * m ** 2 / 4, m), 3 * THETA / (2 * m)


def trnorm(a):
    return np.abs(np.linalg.eigvalsh(a)).sum()


def energies(m, n, seed):
    rng = np.random.default_rng(seed)
    x = words(m).astype(float)
    for _ in range(n):
        yield np.einsum('xi,ij,xj->x', x, signs(m, rng), x)


def rescale2():
    lams = np.linspace(0, 1.1, 111)
    cs = np.array([0, .25, .5, .75, 1.0, 1.25, 1.5, 2.0])
    out = {}
    for m, n in ((8, 300), (11, 150), (14, 60)):
        cl, g = clean_part(m)
        clean = np.array([gram(cl, None, l * g) for l in lams])
        d = np.zeros((n, len(cs), len(lams)))
        for k, E in enumerate(energies(m, n, 200 + m)):
            for l, c in enumerate(cs):
                C = gram(cl, amplitude(c / np.sqrt(m) * E), g)
                d[k, l] = np.abs(np.linalg.eigvalsh(C - clean)).sum(1)
        out[f'mean_{m}'] = d.mean(0).astype(np.float32)
        out[f'se_{m}'] = (d.std(0, ddof=1) / np.sqrt(n)).astype(np.float32)
        print('rescale2 m', m, flush=True)
        save('rescale2', c=cs, lam=lams, **out)


def distance2():
    ms = [5, 8, 11, 14, 17]
    ns = [800, 600, 400, 150, 40]
    cs = np.array([.5, .8, 1.0, 1.5, 2.0])
    scaled = np.full((len(ms), len(cs)), np.nan)
    se, unscaled, sep = scaled.copy(), scaled.copy(), scaled.copy()
    for a, (m, n) in enumerate(zip(ms, ns)):
        cl, g = clean_part(m)
        plain = gram(cl, None, g)
        ref = [gram(cl, None, np.exp(-c ** 2 / 2) * g) for c in cs]
        d, u = np.zeros((n, len(cs))), np.zeros((n, len(cs)))
        for k, E in enumerate(energies(m, n, 300 + m)):
            for l, c in enumerate(cs):
                C = gram(cl, amplitude(c / np.sqrt(m) * E), g)
                d[k, l] = trnorm(C - ref[l])
                u[k, l] = trnorm(C - plain)
        scaled[a], se[a] = d.mean(0), d.std(0, ddof=1) / np.sqrt(n)
        unscaled[a] = u.mean(0)
        sep[a] = [trnorm(r - plain) for r in ref]
        print('distance2 m', m, flush=True)
        save('distance2', m=ms, n=ns, c=cs, scaled=scaled, se=se,
             unscaled=unscaled, gap=sep)


if __name__ == '__main__':
    for block in sys.argv[1:]:
        t0 = time.time()
        globals()[block]()
        print(block, 'done in', round(time.time() - t0), 's', flush=True)
