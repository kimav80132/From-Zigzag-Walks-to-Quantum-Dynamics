"""The gap's energy read off the walk's own matrices, with the tick kept (28 Nov 2026, after an objection to the redo draft).  hbar = c = 1, tick = 1.
 1. own clock: M = [[-s, a],[a, s]]; the SUM of the two counters (1,1) grows and the DIFFERENCE (1,-1) dies at s = 0 (rates +a, -a); in a wall (large A) the same
 2. a pattern fits when what leaves the left wall as the sum arrives at the right wall as the difference: (1 1) e^{LM} (1 1)^T = 0  <=>  rate (k - 1/2) pi/L  (a = 0)
 3. the tick table U (2L x 2L): det(1 - uU) = 1 + u^{2L}: no walker going round, or one going round once with the sign of two flips
 4. one turn angle, added over the decays: -(1/pi) int_0^inf ln[(1 - e^{-s+i th})(1 - e^{-s-i th})] ds = 2 pi B_2(th/2 pi) = pi/3 - th + th^2/(2 pi)
 5. THE ENERGY FROM THE TABLE: E = -(1/pi) int_0^inf ln det(1 - e^{-s}U) ds = (1/pi) sum_{t>=1} Tr U^t / t^2 = pi sum_j B_2(th_j/2 pi)
    for the gap with no flips this is -pi/(24 L) EXACTLY, at every L, tick kept, nothing set aside
 6. the other reading, minus the sum of the turn angles in (0, pi): pi L/2... no gap term (its weight has a second corner at th = pi; B_2's has one, at th = 0)
 7. walls that also turn the pair by 2 pi x: E(x) = (pi/2L)[(x+1/2)^2 - 1/12] exactly on the lattice; E(x) - E(0) = (pi/L) S(x);
    S(x) = -(1/pi^2) sum_m sin^2(pi m x)/m^2
 8. a ring of N sites with two wall sites, gaps L1 and L2: no flips: E = -pi/24L1 - pi/24L2 exactly; so moving a wall is felt from both sides
 9. the same ring with flips (coin angle th0 in the gaps): three ways to get E agree; the part that depends on where the wall is follows the
    continuum integral -(1/pi) int ln[1 + (kappa-a)/(kappa+a) e^{-2 kappa L}] ds for both gaps (second differences)
"""
import numpy as np, mpmath as mp
mp.mp.dps = 25
fails = []
def ok(msg, cond):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond: fails.append(msg)
B2 = lambda y: y*y - y + 1.0/6

def ring(N, walls, th0, wallturn=None):
    """2N amounts: F_z (index z), B_z (index N+z). Move (F right, B left, on the ring), then the coin at the site arrived at."""
    S = np.zeros((2*N, 2*N))
    for z in range(N):
        S[(z+1) % N, z] = 1; S[N + (z-1) % N, N+z] = 1
    C = np.zeros((2*N, 2*N))
    for z in range(N):
        th = np.pi/2 if z in walls else th0
        c, s = np.cos(th), np.sin(th)
        C[z, z] = c; C[z, N+z] = s; C[N+z, z] = -s; C[N+z, N+z] = c
    return C @ S
def angles(U): return np.mod(np.angle(np.linalg.eigvals(U)), 2*np.pi)
def E_B(U): return np.pi*np.sum(B2(angles(U)/(2*np.pi)))
def E_A(U):
    a = angles(U); a = np.where(a > np.pi, 2*np.pi - a, a)
    return -np.sum(a)/2

# 1
a, A, s0 = 0.7, 40.0, 0.0
M = np.array([[-s0, a], [a, s0]])
ok("1. M (1,1) = +a (1,1) and M (1,-1) = -a (1,-1): along the walk's own clock the sum of the counters grows and the difference dies",
   np.allclose(M@[1, 1], a*np.array([1, 1])) and np.allclose(M@[1, -1], -a*np.array([1, -1])))

# 2
L = 7.0; good = True
for k in (1, 2, 5):
    Om = (k-0.5)*np.pi/L
    v = np.array([np.exp(-1j*Om*L), np.exp(1j*Om*L)])          # e^{LM} (1,1) at a = 0 on the turning pattern s = i Omega
    good &= abs(v[0]+v[1]) < 1e-12 and abs(abs(v[0]-v[1]) - 2) < 1e-12
ok("2. no flips, pattern (k - 1/2) pi/L: the sum that leaves the left wall arrives as the pure difference ((1 1).v = 0, |(1 -1).v| = 2), k = 1, 2, 5", good)

# 3 and 5, the gap alone: a ring cut by ONE wall site is a gap whose two walls are the two faces of that site
def gap(Lg):
    U = np.zeros((2*Lg, 2*Lg))
    for z in range(Lg):
        if z+1 < Lg: U[z+1, z] = 1
        else: U[Lg+z, z] = -1
        if z-1 >= 0: U[Lg+z-1, Lg+z] = 1
        else: U[z, Lg+z] = 1
    return U
good3 = True
for Lg in (3, 5, 12):
    U = gap(Lg)
    for u in (0.3, 0.9, 1.7):
        good3 &= abs(np.linalg.det(np.eye(2*Lg) - u*U) - (1 + u**(2*Lg))) < 1e-9
ok("3. det(1 - uU) = 1 + u^{2L} for L = 3, 5, 12 at u = 0.3, 0.9, 1.7", good3)

# 4
good4 = True
for th in (0.2, 1.0, 3.0, 5.5):
    I = -mp.quad(lambda s: mp.log(1 - 2*mp.exp(-s)*mp.cos(th) + mp.exp(-2*s)), [0, 0.5, 2, 10, 60])/mp.pi
    good4 &= abs(I - 2*mp.pi*B2(th/(2*np.pi))) < 1e-10 and abs(2*np.pi*B2(th/(2*np.pi)) - (np.pi/3 - th + th*th/(2*np.pi))) < 1e-12
ok("4. one pair of turn angles +-th added over the decays weighs 2 pi B_2(th/2 pi) = pi/3 - th + th^2/2 pi (th = 0.2, 1, 3, 5.5)", good4)

# 5
rows = []; good5 = True
for Lg in (3, 12, 40):
    U = gap(Lg)
    eb = E_B(U)
    tr = sum((2*Lg*(-1)**m)/(2.0*m*Lg)**2 for m in range(1, 200001))/np.pi        # Tr U^t = 2L(-1)^m at t = 2mL, else 0
    integ = float(-mp.quad(lambda s: mp.log(1 + mp.exp(-2*Lg*s)), [0, 0.1, 1, 10])/mp.pi)
    rows.append("L=%d: %.12f, %.12f, %.12f against -pi/24L = %.12f" % (Lg, eb, tr, integ, -np.pi/(24*Lg)))
    good5 &= abs(eb + np.pi/(24*Lg)) < 1e-10 and abs(tr + np.pi/(24*Lg)) < 1e-9 and abs(integ + np.pi/(24*Lg)) < 1e-10
ok("5. E = pi sum_j B_2(th_j/2 pi) = (1/pi) sum_t Tr U^t/t^2 = -(1/pi) int ln det(1 - e^{-s}U) ds, tick kept:  " + ";  ".join(rows), good5)

# 6
ea = [E_A(gap(Lg)) for Lg in (3, 12, 40)]
ok("6. minus the sum of the turn angles in (0, pi): %.6f, %.6f, %.6f = -pi L/2 at L = 3, 12, 40: no gap term in that reading" % tuple(ea),
   all(abs(e + np.pi*Lg/2) < 1e-9 for e, Lg in zip(ea, (3, 12, 40))))

# 7: two pairs; the right wall also turns the pair (u, v) by alpha
def gap4(Lg, alpha):
    U2 = gap(Lg); R = np.array([[np.cos(alpha), -np.sin(alpha)], [np.sin(alpha), np.cos(alpha)]])
    U = np.zeros((4*Lg, 4*Lg))
    for i in range(2*Lg):
        for j in range(2*Lg):
            if U2[i, j] != 0:
                U[2*i:2*i+2, 2*j:2*j+2] = (R*U2[i, j]) if (j == Lg-1 and i == 2*Lg-1) else np.eye(2)*U2[i, j]
    return U
good7 = True; rows = []
Lg = 9
for alpha in (0.0, np.pi, -np.pi/2, 0.7, 2.2):
    phi = (np.pi + alpha) % (2*np.pi)
    x = (phi if phi > 0 else 2*np.pi)/(2*np.pi) - 1
    e = E_B(gap4(Lg, alpha))/2                                 # two pairs in the table: half of its sum is the walker's energy
    tgt = (np.pi/(2*Lg))*((x+0.5)**2 - 1/12)
    Sx = x*(x+1)/2
    ser = -float(mp.nsum(lambda m: mp.sin(mp.pi*m*x)**2/m**2, [1, mp.inf], method='direct', steps=[20000]))/np.pi**2 if False else -sum(np.sin(np.pi*m*x)**2/m**2 for m in range(1, 400001))/np.pi**2
    good7 &= abs(e - tgt) < 1e-10 and abs((tgt - np.pi/(12*Lg)) - np.pi*Sx/Lg) < 1e-12 and abs(ser - Sx) < 1e-5
    rows.append("x=%.3f: E L/pi=%.6f, S(x)=%.6f" % (x, e*Lg/np.pi, Sx))
ok("7. walls that turn the pair by 2 pi x, L = 9, tick kept: E(x) = (pi/2L)[(x+1/2)^2 - 1/12]; E(x) - E(0) = (pi/L) S(x); "
   "S(x) = -(1/pi^2) sum sin^2(pi m x)/m^2   [%s]" % "; ".join(rows), good7)

# 8
N = 60; good8 = True; rows = []
for w in (7, 20, 30):
    e = E_B(ring(N, {0, w}, 0.0)); tgt = -np.pi/(24*w) - np.pi/(24*(N-w))
    good8 &= abs(e - tgt) < 1e-10; rows.append("L1=%d, L2=%d: %.10f" % (w, N-w, e))
eA8 = [E_A(ring(N, {0, w}, 0.0)) for w in (7, 20, 30)]
ok("8. ring of %d sites, two wall sites, no flips: E = -pi/24L1 - pi/24L2 exactly [%s]; the other reading gives %.6f, %.6f, %.6f = -N pi/2 wherever the wall is"
   % (N, "; ".join(rows), eA8[0], eA8[1], eA8[2]), good8 and all(abs(v + N*np.pi/2) < 1e-8 for v in eA8))

# 9
N = 240; th0 = 0.05
def Egap_c(aa, Lg):
    f = lambda s: mp.log(1 + (mp.sqrt(s*s+aa*aa)-aa)/(mp.sqrt(s*s+aa*aa)+aa)*mp.exp(-2*mp.sqrt(s*s+aa*aa)*Lg))
    return float(-mp.quad(f, [0, aa, 1, 5, 40])/mp.pi)
U = ring(N, {0, 26}, th0)
e1 = E_B(U)
e2 = float(-mp.quad(lambda s: mp.log(abs(mp.det(mp.matrix(np.eye(2*N) - float(mp.exp(-s))*U)))) if False else mp.mpf(np.linalg.slogdet(np.eye(2*N) - float(mp.exp(-s))*U)[1]), [0, 0.02, 0.1, 0.5, 2, 8, 30])/mp.pi)
ws = list(range(16, 41))
Es = np.array([E_B(ring(N, {0, w}, th0)) for w in ws])
d2 = Es[2:] + Es[:-2] - 2*Es[1:-1]
Gc = lambda Lg: Egap_c(th0, Lg)
cont = np.array([Gc(w) + Gc(N-w) for w in ws]); d2c = cont[2:] + cont[:-2] - 2*cont[1:-1]
rel = np.abs(d2/d2c - 1).max()
eA9 = [E_A(ring(N, {0, w}, th0)) for w in (16, 26, 40)]
ok("9. ring of %d sites, coin angle %.2f in the gaps: E from the turn angles %.9f = from the integral over decays %.9f; second differences in the wall's place "
   "against the continuum integral for both gaps, walls 16..40: within %.1f%% (at 26: %.3e against %.3e); the other reading: %.6f, %.6f, %.6f (no dependence)"
   % (N, th0, e1, e2, 100*rel, d2[9], d2c[9], eA9[0], eA9[1], eA9[2]),
   abs(e1-e2) < 1e-6 and rel < 0.08 and max(eA9) - min(eA9) < 1e-7)

print("\n%s" % ("ALL PASS" if not fails else "FAILED: %d" % len(fails)))
