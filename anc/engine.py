"""Bell Gram matrix of the pulse protocol for H(x) = H0(x) - J(x).

Leaves are diagonal in the X basis (word x), the core has two qubits and
qubit 1 of the core is the input site. An operator that commutes with every
leaf X is stored as an array M[x, a, b] of core matrices, x = 0..2^m-1
(bit i set means x_i = -1).
"""
import numpy as np

PAULI = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
         np.diag([1.0, -1.0])]                      # I X Y Z
CORE = [np.kron(a, b) for a in PAULI for b in PAULI]
W_ALL = [(a != 0) + (b != 0) for a in range(4) for b in range(4)]
W_XY = [(a in (1, 2)) + (b in (1, 2)) for a in range(4) for b in range(4)]
P1 = [np.kron(P, np.eye(2)) for P in PAULI]
ETA = [1, -1, -1, -1]


def sigma(P, D):
    return 1 if P == 0 or D == 0 or P == D else -1


def words(m):
    return 1 - 2 * ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1)


def energy(m, eps):
    """sum_{i<j} eps_ij x_i x_j for every word; eps strictly upper triangular."""
    x = words(m).astype(float)
    return np.einsum('xi,ij,xj->x', x, eps, x)


def signs(m, rng):
    return np.triu(rng.choice([-1.0, 1.0], size=(m, m)), 1)


def amplitude(J):
    """B = exp(J/2)/sqrt(mean exp J)."""
    w = np.exp(J - J.max())
    return np.sqrt(w / w.mean())


def walsh(a, m):
    """Unnormalized Walsh-Hadamard transform along axis 0 (length 2^m)."""
    shape = a.shape
    a = a.reshape(shape[0], -1).copy()
    for i in range(m):
        b = a.reshape(2 ** (m - i - 1), 2, 2 ** i, -1)
        u, v = b[:, 0].copy(), b[:, 1].copy()
        b[:, 0] = u + v
        b[:, 1] = u - v
    return a.reshape(shape)


def popcount(m):
    return ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1).sum(1)


def core_superop(g, weights):
    """16x16 matrix of the core part of the pulse acting on row-major vec(M)."""
    S = np.array([c.reshape(16) for c in CORE])          # 16 x 16
    ph = np.exp(1j * g * np.array(weights))
    return (S.T * ph) @ S.conj() / 4


class Clean:
    """Data that does not depend on the signs or on the pulse."""

    def __init__(self, H0, t, m):
        self.m = m
        lam, V = np.linalg.eigh(H0)                      # batched over x
        Vh = V.conj().transpose(0, 2, 1)
        U = (V * np.exp(-1j * t * lam)[:, None, :]) @ Vh
        shift = lam.min()
        half = (V * np.exp(-(lam - shift) / 2)[:, None, :]) @ Vh
        Z = np.exp(-(lam - shift)).sum(1).mean() / 4
        self.A0 = half / np.sqrt(Z)
        self.p = np.exp(-(lam - shift)).sum(1) / 4 / Z
        Uh = U.conj().transpose(0, 2, 1)
        self.O = [U @ P @ Uh for P in P1]
        self.pop = popcount(m)


def gram(cl, B, g, weights=W_ALL, ds=(0, 1, 2, 3), amp=None):
    """Choi matrix C[D,E] = <V_E, V_D> (D,E in ds). B=None means no signs."""
    m = cl.m
    N = 2 ** m
    A = cl.A0 if amp is None else amp
    if B is not None:
        norm = np.sqrt((B ** 2 * cl.p).mean())
        A = A * (B / norm)[:, None, None]
    ph = np.exp(1j * g * cl.pop)
    K = core_superop(g, weights)
    total = [0] * len(ds)
    for P in range(4):
        M = cl.O[P] @ A
        hat = walsh(M, m) * ph[:, None, None]
        hat = (hat.reshape(N, 16) @ K.T).reshape(N, 4, 4)
        W = ETA[P] * (walsh(hat, m) / N) @ cl.O[P]
        for k, D in enumerate(ds):
            total[k] = total[k] + sigma(P, D) * W
    V = [ETA[D] / 4 * total[k] @ cl.O[D] for k, D in enumerate(ds)]
    n = len(ds)
    C = np.zeros((n, n), complex)
    for i in range(n):
        for j in range(n):
            C[i, j] = np.vdot(V[j], V[i]) / 4 / N
    return C


def test_H0(m, b, extra=0, penalty=None):
    """H0 = b(x)/m^2 sum_j D_j sum_{i in G_j} x_i, groups of l leaves after
    the first `extra` leaves; b is an array over words. D_X = XX, D_Z = ZZ,
    D_Y = D_X D_Z."""
    l = (m - extra) // 3
    x = words(m)
    DX = np.kron(PAULI[1], PAULI[1])
    DZ = np.kron(PAULI[3], PAULI[3])
    D = [DX, DX @ DZ, DZ]                                # groups X, Y, Z
    H = 0
    for j in range(3):
        f = x[:, extra + j * l: extra + (j + 1) * l].sum(1)
        H = H + (b * f / m ** 2)[:, None, None] * D[j]
    if penalty is not None:
        H = H + penalty[:, None, None] * np.eye(4)
    return H
