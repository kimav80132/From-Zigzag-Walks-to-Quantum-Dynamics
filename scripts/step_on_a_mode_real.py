"""The discrete step of the walk 'on a mode', with real matrices only (every imaginary unit is a matrix that can be written out). 15 Nov 2026.
Master III.15e: r = (u+, u-, v+, v-); AA = diag(1,-1,1,-1); TT = the turn; JJ = the walker's own turn; on a mode the pair winds along x, d/dx -> k JJ;
G(k) = -ck AA JJ + a TT.
  1. one tick on a mode = coin after move: W(k) = exp(a dt TT) exp(-k eps AA JJ), eps = c dt; written out (C = cos k eps, S = sin k eps, c = cos a dt, s = sin a dt).
  2. it is the complex 2x2 [[c z, s/z], [-s z, c/z]] with z = C - iS, read with u + i v (i = JJ).
  3. (W(k) - 1)/dt -> G(k) as dt -> 0.
  4. ring of 3 sites, four detectors per site (12 real counters): the step is real, and its closed-route sums tr W^n are the sum over the three winding
     angles k eps = 0, +120, -120 degrees of tr W(k)^n.
"""
import numpy as np, sys
from scipy.linalg import expm
ok_all = True
def ok(msg, cond):
    global ok_all; ok_all = ok_all and bool(cond); print(("PASS  " if cond else "FAIL  ") + msg)
AA = np.diag([1., -1, 1, -1]); TT = np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0.]]); JJ = np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0.]])
def Wk(ke, th):
    C, S, c, s = np.cos(ke), np.sin(ke), np.cos(th), np.sin(th)
    return np.array([[ c*C,  s*C,  c*S, -s*S],
                     [-s*C,  c*C, -s*S, -c*S],
                     [-c*S,  s*S,  c*C,  s*C],
                     [ s*S,  c*S, -s*C,  c*C]])
ke, th = 0.7, 0.3
ok("1. the written 4x4 equals exp(a dt TT) exp(-k eps AA JJ); it preserves lengths", np.allclose(Wk(ke, th), expm(th*TT)@expm(-ke*AA@JJ)) and np.allclose(Wk(ke, th).T@Wk(ke, th), np.eye(4)))
z = np.cos(ke) - 1j*np.sin(ke); c, s = np.cos(th), np.sin(th); W2 = np.array([[c*z, s/z], [-s*z, c/z]])
real4 = np.block([[W2.real, -W2.imag], [W2.imag, W2.real]])            # u + i v  ->  (u, v):  a + ib  ->  [[a, -b], [b, a]]
ok("2. the complex 2x2 with z = C - iS, read with u + i v, is the same real 4x4", np.allclose(real4, Wk(ke, th)))
a_, c_, k_ = 1.3, 1.0, 0.8; errs = []
for dt in (1e-2, 1e-3, 1e-4):
    errs.append(np.abs((Wk(k_*c_*dt, a_*dt) - np.eye(4))/dt - (-c_*k_*AA@JJ + a_*TT)).max())
ok("3. (W(k) - 1)/dt -> G(k) = -ck AA JJ + a TT (errors %.1e, %.1e, %.1e)" % tuple(errs), errs[0] > 5*errs[1] > 25*errs[2])
# 4  ring of 3 sites, counters (u+, u-, v+, v-) at each site; move: forward counters go up one site, backward ones down; then the coin at each site
Ns = 3; n = 4*Ns; W = np.zeros((n, n)); idx = lambda x, comp: 4*(x % Ns) + comp
shift = np.zeros((n, n))
for x in range(Ns):
    for comp in range(4):
        y = x + 1 if comp in (0, 2) else x - 1                         # u+ and v+ move up, u- and v- move down
        shift[idx(y, comp), idx(x, comp)] = 1
coin = np.kron(np.eye(Ns), expm(th*TT)); Wring = coin@shift
tr = lambda M, m: np.trace(np.linalg.matrix_power(M, m))
good = all(abs(tr(Wring, m) - sum(tr(Wk(ang, th), m) for ang in (0, 2*np.pi/3, -2*np.pi/3))) < 1e-10 for m in range(1, 9))
ok("4. ring of 3 sites with four detectors per site: tr W^n = sum over the winding angles 0, +120, -120 degrees of tr W(k)^n, n = 1..8", good and np.isrealobj(Wring))
print("ALL PASS" if ok_all else "SOME FAILED"); sys.exit(0 if ok_all else 1)
