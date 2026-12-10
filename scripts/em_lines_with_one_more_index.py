"""The electromagnetic lines with one more index (the usual non-abelian field), carried into the walk. 1+1, t-reading, hbar = c = 1.
One kind: r = (u+, u-, v+, v-), III.15e's matrices AA (direction), TT (flip), JJ (the walker's own turn):
   d_t r = [-AA d_x + a TT - (Phi - AA A_x) JJ] r                         (III.8c (10a), V.2 (E))
Two kinds: R = (r of kind 1, r of kind 2). Usual field: i -> i sigma_a/2 on the kind index. With i = JJ the three real turns are
   G1 = sigma_x (x) JJ,   G2 = eps (x) 1,   G3 = sigma_z (x) JJ,   eps = [[0,1],[-1,0]]:
   d_t R = [-AA d_x + a TT - (Phi^a - AA A_x^a) G_a/2] R."""
import numpy as np
from scipy.linalg import expm
ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name)
A4 = np.diag([1., -1, 1, -1]); T4 = np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0.]]); J4 = np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0.]])
I2, I4 = np.eye(2), np.eye(4); sx = np.array([[0,1],[1,0.]]); sz = np.diag([1.,-1]); eps = np.array([[0,1],[-1,0.]])
AA, TT, JJ = np.kron(I2, A4), np.kron(I2, T4), np.kron(I2, J4)
G = [np.kron(sx, J4), np.kron(eps, I4), np.kron(sz, J4)]
com = lambda P, Q: P@Q - Q@P
check("1. the three turns are real, antisymmetric, square -1, and commute with the direction matrix and with the flip (both kinds flip at the same rate)",
      all(np.allclose(g.T, -g) and np.allclose(g@g, -np.eye(8)) and np.allclose(com(g, AA), 0) and np.allclose(com(g, TT), 0) for g in G))
s = [np.sign((com(G[i], G[j]) @ G[k].T).trace()) for i, j, k in ((0,1,2),(1,2,0),(2,0,1))]
check("2. they do not commute: [G1,G2] = %+d * 2 G3, [G2,G3] = %+d * 2 G1, [G3,G1] = %+d * 2 G2" % tuple(s),
      all(np.allclose(com(G[i], G[j]), s[n]*2*G[k]) for n, (i, j, k) in enumerate(((0,1,2),(1,2,0),(2,0,1)))))
P1 = np.kron(np.diag([1., 0]), I4); rng = np.random.default_rng(2); R = rng.normal(size=8)
rates = [R @ (P1@(-g/2) + (-g/2).T@P1) @ R for g in G]; tot = [R @ ((-g/2) + (-g/2).T) @ R for g in G]
check("3. the count of kind 1 alone is changed by G1 and G2 (rates %.3f, %.3f) and not by G3 (%.1e); the total count by none" % tuple(rates),
      abs(rates[0]) > 1e-3 and abs(rates[1]) > 1e-3 and abs(rates[2]) < 1e-12 and np.allclose(tot, 0))
al, be = 0.3, 0.5; U1, U2 = expm(al*G[0]/2), expm(be*G[1]/2)
check("4. order matters: turn 1 then turn 2 differs from 2 then 1 (difference %.3f); for one kind (JJ alone) it never does" % np.abs(U2@U1-U1@U2).max(),
      np.abs(U2@U1-U1@U2).max() > 1e-2)
# 5. a turn that only re-labels (g(t,x) at each event) gives potentials with zero field ONLY if the commutator term is kept
def g_of(t, x): return expm((0.4*np.sin(x)+0.2*t)*G[0]/2) @ expm((0.3*x*t)*G[1]/2) @ expm(0.5*np.cos(x-t)*G[2]/2)
h = 1e-4
def pots(t, x):
    g = g_of(t, x); At = (g_of(t+h, x)-g_of(t-h, x))/(2*h) @ g.T; Ax = (g_of(t, x+h)-g_of(t, x-h))/(2*h) @ g.T
    return At, Ax
t0, x0 = 0.3, 0.7; At, Ax = pots(t0, x0)
dAx_dt = (pots(t0+h, x0)[1]-pots(t0-h, x0)[1])/(2*h); dAt_dx = (pots(t0, x0+h)[0]-pots(t0, x0-h)[0])/(2*h)
plain = dAx_dt - dAt_dx; full = plain - com(At, Ax)
check("5. re-labelling only: d_t A_x - d_x A_t = %.3f is NOT zero, but with the extra term -[A_t, A_x] it is (%.1e)" % (np.abs(plain).max(), np.abs(full).max()),
      np.abs(plain).max() > 1e-2 and np.abs(full).max() < 1e-5)
# 6. the stuck point: a turn on ONE time sense only (forward counters), as the usual weak field acts on one handedness
Pp, Pm = (np.eye(8)+AA)/2, (np.eye(8)-AA)/2
check("6. a turn on the forward counters only commutes with the direction matrix but not with the flip", all(np.allclose(com(g@Pp, AA), 0) and not np.allclose(com(g@Pp, TT), 0) for g in G))
hh = expm(0.7*G[0]/2); gL = Pm + Pp@hh
newflip = gL @ TT @ gL.T
check("7. after such a turn the flip is no longer TT: it is TT (P+ h^-1 + P- h): it lands on a turned mixture of the kinds",
      np.allclose(newflip, TT@(Pp@hh.T + Pm@hh)) and not np.allclose(newflip, TT))
print("ALL PASS" if ok else "SOME FAILED")
