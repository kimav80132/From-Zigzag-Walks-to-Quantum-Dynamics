"""From the walk's own equation (clock x, probabilities P_+, P_-) to the gap's energy: each step of the chain shown on 28 Nov 2026.  c = hbar = 1.
 1. the lines with the weight e^{-kt}: d_x (Q+, Q-) = M_k (Q+, Q-), M_k = [[-k, a],[a, k]]  (checked on the step rule of III.2, numerically)
 2. a wall = a stretch X with a large flip rate A: on P (loss in) it tends to (1/2)[[1,1],[1,1]]: only the sum is left, shared equally
 3. the gap (a = 0, width d): diag(e^{-kd}, e^{+kd})
 4. wall, gap, wall: (1/2)[[1,1],[1,1]] diag(e^{-kd}, e^{kd}) (1/2)[[1,1],[1,1]] = cosh(kd) (1/2)[[1,1],[1,1]];  cosh(kd) = E_P[e^{-k Dt}], Dt = +-d
 5. with a flip rate a in the gap the same average is e^{-ad}(cosh w d + (a/w) sinh w d), w = sqrt(a^2 + k^2): equal to the integral of e^{-kt} over
    III.14's kernel (the delta and the Bessel terms), started with either sense with chance 1/2
 6. cosh(kd) = prod_j (1 + k^2/W_j^2), W_j = (j - 1/2) pi/d
 7. mean time displacement under the weight: <Dt>_k = -d/dk ln cosh(kd) = -d tanh(kd);  -(1/pi) int_0^inf k (<Dt>_k + d) dk = -pi/(24 d)
 8. the same number from the ladder: (pi/d)[zeta(-1) - S(-1/2)] = pi/(24 d) = (1/pi) int_0^inf ln(1 + e^{-2kd}) dk
 9. both sides: two gaps d1 + d2 fixed: the part k(d1 + d2) of ln[cosh(k d1) cosh(k d2)] does not change when the wall between them moves
"""
import numpy as np, mpmath as mp
from scipy.linalg import expm
mp.mp.dps = 25
fails = []
def ok(msg, cond):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond: fails.append(msg)
half = 0.5*np.ones((2, 2))

# 1: the step rule of III.2 on a pattern e^{+kt} in t (so that int e^{-kt}... has the tilt k): P_eps(t; x+dx) = (1 - a dx) P_eps(t - eps dx; x) + a dx P_-eps(t; x)
a, k, dx = 0.7, 0.9, 1e-5
q = np.array([0.3, 1.1])                       # the weighted amounts L = int e^{-kt} P dt of the two senses
step = np.array([[(1-a*dx)*np.exp(-k*dx), a*dx], [a*dx, (1-a*dx)*np.exp(+k*dx)]])      # shifting t by +dx multiplies int e^{-kt} P by e^{-k dx}
gen = (step - np.eye(2))/dx
ok("1. one step of the walk on the weighted amounts is 1 + dx ([[-k, a],[a, k]] - a): the loss -a and M_k (%.1e)" % np.abs(gen - (np.array([[-k, a], [a, k]]) - a*np.eye(2))).max(),
   np.abs(gen - (np.array([[-k, a], [a, k]]) - a*np.eye(2))).max() < 1e-4)

# 2
rows = []
for A, X in ((50., 1.0), (400., 0.5), (5000., 0.2)):
    W = expm(X*(np.array([[-k, A], [A, k]]) - A*np.eye(2)))          # the loss kept in: the step on P itself
    rows.append((A, np.abs(W-half).max()))
ok("2. a wall with flip rate A over a stretch X, on P: distance from (1/2)[[1,1],[1,1]]: %s" % ", ".join("A=%g: %.1e" % r for r in rows), rows[-1][1] < 1e-3 and rows[0][1] > rows[-1][1])

# 3, 4
d = 1.3
G = np.diag([np.exp(-k*d), np.exp(k*d)])
ok("3-4. wall, gap, wall = cosh(kd) (1/2)[[1,1],[1,1]] (%.0e); cosh(kd) = (1/2)e^{-kd} + (1/2)e^{+kd}: the walker crosses forward or backward with chance 1/2"
   % np.abs(half@G@half - np.cosh(k*d)*half).max(), np.allclose(half@G@half, np.cosh(k*d)*half))

# 5: III.15d (1) with the loss put back: P_{++} = e^{-a tau}[delta(t - tau) + (a/2) sqrt((tau+t)/(tau-t)) I_1], P_{-+} = e^{-a tau}(a/2) I_0, and the mirror
tau = d; w = np.sqrt(a*a+k*k)
I1p = mp.quad(lambda t: mp.exp(-k*t)*(a/2)*mp.sqrt((tau+t)/(tau-t))*mp.besseli(1, a*mp.sqrt(tau*tau-t*t)), [-tau, 0, tau])
I1m = mp.quad(lambda t: mp.exp(-k*t)*(a/2)*mp.sqrt((tau-t)/(tau+t))*mp.besseli(1, a*mp.sqrt(tau*tau-t*t)), [-tau, 0, tau])
I0 = mp.quad(lambda t: mp.exp(-k*t)*(a/2)*mp.besseli(0, a*mp.sqrt(tau*tau-t*t)), [-tau, 0, tau])
avg = mp.exp(-a*tau)*0.5*(mp.exp(-k*tau) + I1p + mp.exp(k*tau) + I1m + 2*I0)
closed = np.exp(-a*d)*(np.cosh(w*d) + (a/w)*np.sinh(w*d))
norm = mp.exp(-a*tau)*0.5*(2 + mp.quad(lambda t: (a/2)*(mp.sqrt((tau+t)/(tau-t))+mp.sqrt((tau-t)/(tau+t)))*mp.besseli(1, a*mp.sqrt(tau*tau-t*t)) + a*mp.besseli(0, a*mp.sqrt(tau*tau-t*t)), [-tau, 0, tau]))
ok("5. flips at the rate a in the gap: the average of e^{-k Dt} over III.14's kernel = %.10f = e^{-ad}(cosh wd + (a/w) sinh wd) = %.10f; the kernel adds to %.10f"
   % (avg, closed, norm), abs(avg-closed) < 1e-8 and abs(norm-1) < 1e-8)

# 6
prod = mp.nprod(lambda j: 1 + (k*d)**2/((j-0.5)*mp.pi)**2, [1, mp.inf])
ok("6. cosh(kd) = %.10f = prod_j (1 + k^2/W_j^2) = %.10f, W_j = (j - 1/2) pi/d" % (np.cosh(k*d), prod), abs(prod - np.cosh(k*d)) < 1e-8)

# 7, 8
Eg = -mp.quad(lambda kk: kk*(-d*mp.tanh(kk*d) + d), [0, 1, 5, 40])/mp.pi
lad = (mp.pi/d)*(mp.zeta(-1) - (-0.5)*(0.5)/2)
integ = mp.quad(lambda kk: mp.log(1+mp.exp(-2*kk*d)), [0, 1, 5, 40])/mp.pi
ok("7-8. -(1/pi) int k (<Dt>_k + d) dk = %.10f = -pi/24d = %.10f; the ladder: (pi/d)[zeta(-1) - S(-1/2)] = %.10f = (1/pi) int ln(1 + e^{-2kd}) dk = %.10f"
   % (Eg, -mp.pi/(24*d), lad, integ), abs(Eg + mp.pi/(24*d)) < 1e-12 and abs(lad - mp.pi/(24*d)) < 1e-15 and abs(integ - mp.pi/(24*d)) < 1e-12)

# 9
D = 3.0; kk = 0.8; vals = []
for d1 in (0.5, 1.0, 1.7):
    d2 = D - d1
    vals.append(np.log(np.cosh(kk*d1)*np.cosh(kk*d2)) - np.log(1+np.exp(-2*kk*d1)) - np.log(1+np.exp(-2*kk*d2)))
ok("9. two gaps with d1 + d2 = 3: ln[cosh(k d1) cosh(k d2)] less the two terms ln(1 + e^{-2 k d}) is %.12f, %.12f, %.12f = k(d1 + d2) - 2 ln 2: the same wherever the wall is"
   % tuple(vals), max(vals)-min(vals) < 1e-12 and abs(vals[0] - (kk*D - 2*np.log(2))) < 1e-12)
print("\n%s" % ("ALL PASS" if not fails else "FAILED: %d" % len(fails)))
