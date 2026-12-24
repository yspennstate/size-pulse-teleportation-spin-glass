"""Compare engine.gram with a direct state-vector simulation of the protocol.

Registers: reference, message, left L (n qubits), right R (n qubits). The state
on (L,R) is kept as a matrix M, meaning (M x I)|Phi>. n = 2 core + m leaves.
"""
import itertools
import numpy as np
from engine import *

H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def kron(*a):
    out = np.eye(1)
    for b in a:
        out = np.kron(out, b)
    return out


def direct(H0, J, t, g, m, xy):
    n = 2 + m
    N = 2 ** n
    Had = kron(*([H1] * m))                       # leaf X basis, leaf m-1 first
    H = 0
    for x in range(2 ** m):
        v = Had[:, x]
        H = H + np.kron(H0[x] - J[x] * np.eye(4), np.outer(v, v.conj()))
    lam, V = np.linalg.eigh(H)
    U = (V * np.exp(-1j * t * lam)) @ V.conj().T
    A = (V * np.exp(-(lam - lam.min()) / 2)) @ V.conj().T
    A = A / np.sqrt(np.trace(A.conj().T @ A).real / N)
    strings, w = [], []
    for s in itertools.product(range(4), repeat=n):
        strings.append(kron(*[PAULI[k] for k in s]))
        w.append(sum(k in (1, 2) if xy else k != 0 for k in s))
    S = np.array([s.reshape(-1) for s in strings])
    ph = np.exp(1j * g * np.array(w))
    K = (S.T * ph) @ S.conj() / N                 # pulse on vec(M)
    psi = np.zeros((2, 2, N, N), complex)         # [ref, msg]
    for r in range(2):
        psi[r, r] = A / np.sqrt(2)
    psi = U.conj().T @ psi
    # swap the message with the first core qubit of L (most significant bit)
    q = psi.reshape(2, 2, 2, N // 2, N)
    psi = q.transpose(0, 2, 1, 3, 4).reshape(2, 2, N, N)
    psi = U @ psi
    psi = (psi.reshape(4, N * N) @ K.T).reshape(2, 2, N, N)
    psi = psi @ U                                 # U^T on R
    Y1 = np.kron(PAULI[2], np.eye(N // 2))
    psi = psi @ Y1.T
    # keep ref and the first qubit of R, trace over message, L, rest of R
    t4 = psi.reshape(2, 2, N, 2, N // 2)          # ref msg L R1 Rrest
    rho = np.einsum('rmljk,smlik->rjsi', t4, t4.conj()) / N
    return rho.reshape(4, 4)


def bell_basis():
    phi = np.array([1, 0, 0, 1]) / np.sqrt(2)
    return np.array([np.kron(np.eye(2), P) @ phi for P in PAULI])


rng = np.random.default_rng(1)
worst = 0
for m, trial in itertools.product((2, 3), range(3)):
    H0 = rng.normal(size=(2 ** m, 4, 4)) + 1j * rng.normal(size=(2 ** m, 4, 4))
    H0 = (H0 + H0.conj().transpose(0, 2, 1)) / 4
    eps = signs(m, rng)
    s = 1.3 / np.sqrt(m)
    J = s * energy(m, eps)
    t, g = 1.7, 0.9
    for xy in (False, True):
        rho = direct(H0, J, t, g, m, xy)
        C = gram(Clean(H0, t, m), amplitude(J), g, W_XY if xy else W_ALL)
        E = bell_basis()
        direct_C = E.conj() @ rho @ E.T
        d = np.abs(direct_C - C).max()
        worst = max(worst, d)
        print(f"m={m} trial={trial} xy={xy}: max entry difference {d:.2e}; "
              f"F={C[0,0].real:.6f} trace={np.trace(C).real:.12f} "
              f"offdiag={np.abs(C - np.diag(np.diag(C))).max():.3f}")
print('worst', worst)
