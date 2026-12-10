"""Point (29 Nov 2026): the interpolation formula is stepping in Pascal's triangle = the walk with the keep-going factor removed, and
Euler-Maclaurin is its small-step limit; "the energy up to some L, and L continuous".  c = 1.
 1. one step dx of the walk's own clock, keep-going factor removed and weight e^{-st} in t: 1 + M dx, M = [[-s, a],[a, s]].  L steps = Pascal's row L:
    (1 + M dx)^L = sum_j C(L, j) (M dx)^j (whole L, exact)
 2. a number of steps that is not whole: the same binomial series with C(L, j) for any L (Newton) converges and equals exp(L ln(1 + M dx));
    small steps at fixed d = L dx: -> e^{dM}  (E = 1 + Delta = e^D)
 3. THE SUM UP TO L: g(k) = (1 1)(step)^k (1 1)^T = the count from wall to wall for a gap of k steps; f(k) = ln g(k) - ln g(k-1) = the growth of the
    count in the k-th step; ln g(L) = ln g(0) + sum_{k=1}^{L} f(k).  f(k) settles (to s per step with no flips, to kappa with flips)
 4. the part that has not settled is the sum up to L of the deviations: sum_{k=1}^{L} [f(k) - s] = ln(1 + e^{-2sL}) - ln 2  (no flips, tick = 1)
 5. the sum formula in its simplest form (the terms tend to 0): sum_{k=1}^{L} h(k) = sum_{k>=1} [h(k) - h(k + L)] gives the same for L NOT whole
    (L = 2.5, 0.3, 7.25), with h(k) = f(k) - s continued by its formula
 6. with flips in the gap the same: sum_{k=1}^{L} [f(k) - kappa] = ln[(1 + r e^{-2 kappa L})/(1 + r)], r = (kappa - a)/(kappa + a)
"""
import numpy as np, mpmath as mp
from scipy.linalg import expm, logm
from scipy.special import binom
fails = []
def ok(m, c):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: fails.append(m)
s, a = 0.6, 0.45
M = np.array([[-s, a], [a, s]]); one = np.eye(2)
dx = 0.05; L = 9
direct = np.linalg.matrix_power(one + M*dx, L); pas = sum(binom(L, j)*np.linalg.matrix_power(M*dx, j) for j in range(L+1))
ok("1. (1 + M dx)^9 = sum_j C(9, j) (M dx)^j (%.0e)" % np.abs(direct-pas).max(), np.allclose(direct, pas))
Lf = 9.37; newton = sum(binom(Lf, j)*np.linalg.matrix_power(M*dx, j) for j in range(60)); viaexp = expm(Lf*logm(one + M*dx))
rows = []
for dd in (0.2, 0.02, 0.002):
    Ld = 1.3/dd; rows.append(np.abs(expm(Ld*logm(one + M*dd)) - expm(1.3*M)).max())
ok("2. L = 9.37 steps: Newton's series = exp(L ln(1 + M dx)) (%.0e); small steps at d = 1.3: distance from e^{dM}: %.1e, %.1e, %.1e" % (np.abs(newton-viaexp).max(), rows[0], rows[1], rows[2]),
   np.abs(newton-viaexp).max() < 1e-12 and rows[2] < rows[1] < rows[0] and rows[2] < 2e-3)
# 3-5: no flips, tick = 1: step = diag(e^{-s}, e^{s})
g = lambda k: mp.exp(-s*k) + mp.exp(s*k)
f = lambda k: mp.log(g(k)) - mp.log(g(k-1))
good = True
for LL in (1, 4, 11):
    good &= abs(sum(f(k) - s for k in range(1, LL+1)) - (mp.log(1 + mp.exp(-2*s*LL)) - mp.log(2))) < 1e-14
ok("3-4. sum_{k=1}^{L} [f(k) - s] = ln(1 + e^{-2sL}) - ln 2 at L = 1, 4, 11; f(k) - s at k = 1, 5, 20: %.4f, %.6f, %.1e (it settles)"
   % (f(1)-s, f(5)-s, f(20)-s), good and abs(f(20)-s) < 1e-9)
h = lambda k: f(k) - s
good5 = True; rows = []
for LL in (2.5, 0.3, 7.25):
    S = mp.nsum(lambda k: h(k) - h(k + LL), [1, mp.inf]); tgt = mp.log(1 + mp.exp(-2*s*LL)) - mp.log(2)
    good5 &= abs(S - tgt) < 1e-12; rows.append("L=%.2f: %.10f, %.10f" % (LL, S, tgt))
ok("5. go to infinity and come back, L not whole: sum_k [h(k) - h(k+L)] against ln(1 + e^{-2sL}) - ln 2 [%s]" % "; ".join(rows), good5)
kap = mp.sqrt(s*s + a*a); r = (kap-a)/(kap+a)
gf = lambda k: 2*mp.cosh(kap*k) + (2*a/kap)*mp.sinh(kap*k)
ff = lambda k: mp.log(gf(k)) - mp.log(gf(k-1))
good6 = True
for LL in (3, 2.5):
    S = mp.nsum(lambda k: (ff(k)-kap) - (ff(k+LL)-kap), [1, mp.inf]); tgt = mp.log((1 + r*mp.exp(-2*kap*LL))/(1 + r))
    good6 &= abs(S - tgt) < 1e-12
ok("6. with flips: sum up to L of [f(k) - kappa] = ln[(1 + r e^{-2 kappa L})/(1 + r)], r = (kappa - a)/(kappa + a), at L = 3 and L = 2.5", good6)
print("\n%s" % ("ALL PASS" if not fails else "FAILED: %d" % len(fails)))
