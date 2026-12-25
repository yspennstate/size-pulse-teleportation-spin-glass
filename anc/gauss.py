"""Gaussian couplings: the constant a of the pulse rescaling and exact finite sizes.

    python gauss.py          writes data/gauss.npz (about one minute)

The energy on m spins has covariance  E J(x)J(y) = m xi(R),  R the overlap.

Part 1.  a = E sech h_1 for the Parisi measure zeta of xi.  zeta is found as the
minimiser of the Parisi functional over distribution functions that are constant
on the cells of a grid in [0,1].  h is the local field diffusion
    dh = xi''(v) zeta[0,v] Phi_y(h,v) dv + sqrt(xi''(v)) dw,   h_0 ~ N(0, xi'(0)),
whose transition kernels are the tilted Gaussian kernels of the Cole-Hopf recursion.

Part 2.  Exact sums over all 2^m words for the generic covariance
    xi(t) = t/4 + c^2 (cosh t - 1),
sampled through its Walsh expansion.
"""
import os
from math import comb

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
DX, CELLS = 0.07, 60


def solve(xi, dxi, L):
    """Return (a, zeta as distribution function on the cells, cell mid-points)."""
    x = np.arange(-L, L + DX / 2, DX)
    edges = np.linspace(0.0, 1.0, CELLS + 1)
    var = np.diff(dxi(edges))
    lin = np.diff(edges * dxi(edges) - xi(edges))      # increments of v xi'(v) - xi(v)
    kern = []
    for v in var:
        r = int(6 * np.sqrt(v) / DX) + 2
        w = np.exp(-(np.arange(-r, r + 1) * DX) ** 2 / (2 * v))
        kern.append((r, w / w.sum()))
    v0 = float(dxi(0.0))
    if v0 > 1e-12:
        start = np.exp(-x * x / (2 * v0))
    else:
        start = (np.abs(x) < DX / 2).astype(float)
    start /= start.sum()
    terminal = np.logaddexp(x, -x) - np.log(2.0)

    def pad(f, r):
        left = f[0] + (f[0] - f[1]) * np.arange(r, 0, -1)
        right = f[-1] + (f[-1] - f[-2]) * np.arange(1, r + 1)
        return np.concatenate([left, f, right])

    def backward(m):
        fs = [terminal]
        f = terminal
        for j in range(CELLS - 1, -1, -1):
            r, w = kern[j]
            g = pad(f, r)
            if m[j] < 1e-9:
                f = np.convolve(g, w, "valid")
            else:
                s = g.max()
                f = s + np.log(np.maximum(np.convolve(np.exp(m[j] * (g - s)), w, "valid"),
                                          1e-300)) / m[j]
            fs.append(f)
        return fs[::-1]

    def forward(m, fs):
        rho = start.copy()
        second = [rho @ np.gradient(fs[0], DX) ** 2]
        for j in range(CELLS):
            r, w = kern[j]
            a = rho * np.exp(-m[j] * fs[j])
            rho = np.maximum(np.convolve(a, w, "full")[r:r + len(x)], 0.0)
            rho = rho * np.exp(m[j] * fs[j + 1])
            rho /= rho.sum()
            second.append(rho @ np.gradient(fs[j + 1], DX) ** 2)
        return rho, np.array(second)

    mid = 0.5 * (edges[:-1] + edges[1:])

    def obj(p):
        e = np.exp(p - p.max())
        e /= e.sum()
        m = np.minimum(np.cumsum(e)[:CELLS], 1.0)
        fs = backward(m)
        value = float(start @ fs[0]) - 0.5 * np.sum(m * lin)
        _, second = forward(m, fs)
        gm = 0.5 * var * (0.5 * (second[:-1] + second[1:]) - mid)
        tail = np.append(np.cumsum(gm[::-1])[::-1], 0.0)
        return value, e * (tail - e @ tail)

    res = minimize(obj, np.zeros(CELLS + 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 600, "ftol": 1e-13, "gtol": 1e-10})
    e = np.exp(res.x - res.x.max())
    e /= e.sum()
    m = np.minimum(np.cumsum(e)[:CELLS], 1.0)
    rho, _ = forward(m, backward(m))
    return float(rho @ (1.0 / np.cosh(x))), m, mid


def sk(c):
    return solve(lambda t: 0.5 * c * c * np.asarray(t) ** 2,
                 lambda t: c * c * np.asarray(t), 12.0 + 0.6 * c * c)


def generic_xi(c):
    return (lambda t: 0.25 * np.asarray(t) + c * c * (np.cosh(t) - 1.0),
            lambda t: 0.25 + c * c * np.sinh(t))


def fwht(v):
    h = 1
    while h < v.size:
        v = v.reshape(-1, 2 * h)
        a, b = v[:, :h].copy(), v[:, h:].copy()
        v[:, :h], v[:, h:] = a + b, a - b
        v = v.ravel()
        h *= 2
    return v


def exact(m, c, samples, rng):
    """Sample means of <B,L_1 B>, <B,L_1 L_2 B> and ||(T-a)B||^2 ingredients."""
    xi, _ = generic_xi(c)
    size = 1 << m
    words = np.arange(size, dtype=np.uint32)
    weight = np.zeros(size, dtype=np.int8)
    for i in range(m):
        weight += ((words >> i) & 1).astype(np.int8)
    # Walsh eigenvalues of the covariance m xi(R): lam_k for sets of size k
    lam = np.zeros(m + 1)
    for k in range(m + 1):
        for j in range(m + 1):
            kraw = sum((-1) ** i * comb(j, i) * comb(m - j, k - i)
                       for i in range(0, min(j, k) + 1) if k - i <= m - j)
            lam[k] += comb(m, j) * kraw * m * float(xi(1.0 - 2.0 * j / m))
        lam[k] /= comb(m, k) * size
    # lam[k] = 2^-m sum_z m xi(1-2|z|/m) chi_A(z) for |A| = k
    lam = np.maximum(lam, 0.0)
    amp = np.sqrt(lam)[weight]
    out = np.zeros((samples, 4))
    for s in range(samples):
        J = fwht(amp * rng.standard_normal(size))
        B = np.exp(0.5 * (J - J.max()))
        B /= np.sqrt(np.mean(B * B))
        TB = np.zeros(size)
        for i in range(m):
            TB += B.reshape(-1, 2, 1 << i)[:, ::-1, :].ravel()
        TB /= m
        f1 = B.reshape(-1, 2, 1)[:, ::-1, :].ravel()
        f12 = f1.reshape(-1, 2, 2)[:, ::-1, :].ravel()
        out[s] = (np.mean(B * f1), np.mean(B * f12), np.mean(B * TB), np.mean(TB * TB))
    return out


def main():
    cs = np.array([1.0, 1.1, 1.2, 1.35, 1.5, 1.65, 1.8, 2.0, 2.25, 2.5, 2.75, 3.0])
    a_sk = []
    for c in cs:
        a_sk.append(np.exp(-c * c / 2) if c <= 1 else sk(c)[0])
        print(f"SK c={c:.2f}  a={a_sk[-1]:.4f}  q={np.exp(-c * c / 2):.4f}", flush=True)
    c = 1.8
    xi, dxi = generic_xi(c)
    a_gen = solve(xi, dxi, 20.0)[0]
    print(f"generic c={c}: a={a_gen:.4f}")
    rng = np.random.default_rng(20261225)
    ms = np.array([8, 10, 12, 14, 16, 18])
    ns = [2000, 1500, 1000, 600, 300, 100]
    mean, err, dist = [], [], []
    for m, n in zip(ms, ns):
        o = exact(int(m), c, n, rng)
        mean.append(o.mean(0))
        err.append(o.std(0) / np.sqrt(n))
        d = o[:, 3] - 2 * a_gen * o[:, 2] + a_gen ** 2
        dist.append(d.mean())
        print(f"m={m}: a1={o[:, 0].mean():.4f}({o[:, 0].std() / np.sqrt(n):.4f}) "
              f"sqrt a2={np.sqrt(o[:, 1].mean()):.4f}  ||(T-a)B||^2={d.mean():.4f}", flush=True)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    np.savez(os.path.join(HERE, "data", "gauss.npz"), c_sk=cs, a_sk=np.array(a_sk),
             c_gen=c, a_gen=a_gen, m=ms, samples=np.array(ns), mean=np.array(mean),
             err=np.array(err), dist=np.array(dist))


if __name__ == "__main__":
    main()
