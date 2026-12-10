"""The chain flip rate -> step on a mode -> eigen-angle -> trace of closed zigzags -> vacuum energy, on the lattice. 15 Nov 2026.
Master VI.4 (D): E_0 = -(1/2) Tr|H| and |eps| = pi/2 - (4/pi) sum_{k odd} cos(k eps)/k^2, Tr U^k = signed count of closed k-tick zigzags.
  1. ring of N sites, four detectors per site, step W = coin after move (real). Its eigen-angles are +-Omega_j, each twice, with
     cos(Omega_j) = cos(a dt) cos(2 pi j/N), j = 0..N-1.
  2. tr W^n = sum_j 4 cos(n Omega_j): the signed sum over closed zigzags of n ticks is a sum over the modes of the turn angle.
  3. -(1/2) sum |eigen-angle| = -(dim/4) pi + (2/pi) sum_{k odd} tr(W^k)/k^2: the vacuum's energy (per tick, in units hbar/dt) is a constant per state
     plus a sum over closed zigzags of an odd number of ticks, weighted 1/k^2.
  4. small tick: Omega_j/dt -> sqrt(a^2 + c^2 k_j^2).
"""
import numpy as np, sys
from scipy.linalg import expm
ok_all = True
def ok(msg, cond):
    global ok_all; ok_all = ok_all and bool(cond); print(("PASS  " if cond else "FAIL  ") + msg)
TT = np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0.]])
def ring(Ns, th):
    n = 4*Ns; shift = np.zeros((n, n))
    for x in range(Ns):
        for comp in range(4):
            y = (x + 1) % Ns if comp in (0, 2) else (x - 1) % Ns
            shift[4*y + comp, 4*x + comp] = 1
    return np.kron(np.eye(Ns), expm(th*TT))@shift
good1 = good2 = good3 = True; shown = []
for Ns, th in ((3, 0.3), (7, 0.5), (8, 0.9), (11, 0.2)):
    W = ring(Ns, th); ang = np.sort(np.abs(np.angle(np.linalg.eigvals(W))))
    Om = np.sort(np.repeat([np.arccos(np.cos(th)*np.cos(2*np.pi*j/Ns)) for j in range(Ns)], 4))
    good1 &= np.allclose(ang, Om, atol=1e-7)
    for n in range(1, 10):
        good2 &= abs(np.trace(np.linalg.matrix_power(W, n)) - sum(4*np.cos(n*o) for o in Om[::4])) < 1e-9
    E0 = -0.5*np.sum(ang); Wk = np.eye(4*Ns); s = 0.0
    for k in range(1, 20001):
        Wk = Wk@W
        if k % 2: s += np.trace(Wk)/k**2
        if k == 400: s400 = s
    series = -(4*Ns/4)*np.pi + (2/np.pi)*s
    good3 &= abs(E0 - series) < 2e-4; shown.append("N = %d, a dt = %.1f: %.5f = %.5f" % (Ns, th, E0, series))
ok("1. eigen-angles of the step on a ring: +-Omega_j, each twice, with cos(Omega_j) = cos(a dt) cos(2 pi j/N) (N = 3, 7, 8, 11)", good1)
ok("2. tr W^n = sum_j 4 cos(n Omega_j) for n = 1..9", good2)
ok("3. -(1/2) sum |eigen-angle| = -(dim/4) pi + (2/pi) sum_{k odd} tr(W^k)/k^2: " + "; ".join(shown), good3)
a, c, k = 1.3, 1.0, 0.8; errs = [abs(np.arccos(np.cos(a*dt)*np.cos(k*c*dt))/dt - np.hypot(a, c*k)) for dt in (1e-1, 1e-2, 1e-3)]
ok("4. Omega/dt -> sqrt(a^2 + c^2 k^2) (errors %.1e, %.1e, %.1e)" % tuple(errs), errs[0] > 50*errs[1] > 2500*errs[2])
# ---- checks for the master's section III.15g, in the master's own tick and count
AA = np.diag([1., -1, 1, -1]); JJ = np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0.]])
def tick(L, th):                                          # III.15a (A) on (Q+, Q-) per site: the master's U of VI.4 (review_v33_loop_sum_on_odd_ring.py)
    U = np.zeros((2*L, 2*L)); c, s = np.cos(th), np.sin(th)
    for y in range(L):
        U[2*y,     2*((y - 1) % L)] += c;  U[2*y,     2*((y + 1) % L) + 1] += s
        U[2*y + 1, 2*((y - 1) % L)] += -s; U[2*y + 1, 2*((y + 1) % L) + 1] += c
    return U
good = True; vals = []
for L, th in ((7, 0.3), (9, 0.6), (12, 0.3), (41, 0.3)):
    U = tick(L, th); eps = -np.angle(np.linalg.eigvals(U)); E0 = eps[eps < 0].sum()
    vt = np.array([np.arccos(np.cos(th)*np.cos(2*np.pi*j/L)) for j in range(L)])
    good &= abs(E0 + vt.sum()) < 1e-9 and np.allclose(np.sort(np.abs(eps)), np.sort(np.repeat(vt, 2)), atol=1e-7)
    good &= all(abs(np.trace(np.linalg.matrix_power(U, n)) - sum(2*np.cos(n*v) for v in vt)) < 1e-9 for n in range(1, 12))
    good &= abs(np.trace(U@U) + 2*L*np.sin(th)**2) < 1e-12
    vals.append("%d sites, coin angle %.1f: E_0 = %.6f" % (L, th, E0))
ok("5. the master's tick U (VI.4): quasi-energies +-vartheta_j once each, cos(vartheta_j) = cos(a dt) cos(2 pi j/N); Tr U^n = sum_j 2 cos(n vartheta_j); "
   "Tr U^2 = -2N sin^2(a dt); E_0 = sum of the negative ones = -sum_j vartheta_j: " + "; ".join(vals), good and abs(-10.950479 - float(vals[0].split('= ')[1])) < 1e-6)
def Wk(ke, th): return expm(th*TT)@expm(-ke*AA@JJ)
good = True
for ke, th in ((0.7, 0.3), (1.9, 1.1), (0.0, 0.4), (0.3, 0.0001)):
    W = Wk(ke, th); cv = np.cos(th)*np.cos(ke); v = np.arccos(cv); K = (W - W.T)/(2*np.sin(v))
    good &= np.allclose(W + W.T, 2*cv*np.eye(4)) and np.allclose(K@K, -np.eye(4)) and np.allclose(W, np.cos(v)*np.eye(4) + np.sin(v)*K) and np.allclose(K@JJ, JJ@K)
    good &= np.allclose(np.linalg.matrix_power(W, 5), np.cos(5*v)*np.eye(4) + np.sin(5*v)*K) and abs(np.trace(np.linalg.matrix_power(W, 5)) - 4*np.cos(5*v)) < 1e-12
a, c, k = 1.3, 1.0, 0.8; dt = 1e-4; W = Wk(k*c*dt, a*dt); v = np.arccos(np.cos(a*dt)*np.cos(k*c*dt)); K = (W - W.T)/(2*np.sin(v)); G = -c*k*AA@JJ + a*TT
ok("6. W_k + W_k^T = 2 cos(a dt) cos(kc dt) 1; W_k = cos(vartheta) 1 + sin(vartheta) K_k with K_k^2 = -1, K_k commuting with JJ; W_k^n = cos(n vartheta) + "
   "sin(n vartheta) K_k; small tick: K_k -> G(k)/omega_k (%.1e); TT and AA JJ anticommute; G(k)^2 = -omega_k^2"
   % np.abs(K - G/np.hypot(a, c*k)).max(),
   good and np.abs(K - G/np.hypot(a, c*k)).max() < 1e-3 and np.allclose(TT@AA@JJ, -AA@JJ@TT) and np.allclose(G@G, -(a*a + c*c*k*k)*np.eye(4)))
C_, S_, ca, sa = np.cos(0.7), np.sin(0.7), np.cos(0.3), np.sin(0.3)
move = np.array([[C_,0,S_,0],[0,C_,0,-S_],[-S_,0,C_,0],[0,S_,0,C_]]); coin = np.array([[ca,sa,0,0],[-sa,ca,0,0],[0,0,ca,sa],[0,0,-sa,ca]])
written = np.array([[ca*C_, sa*C_, ca*S_, -sa*S_], [-sa*C_, ca*C_, -sa*S_, -ca*S_], [-ca*S_, sa*S_, ca*C_, sa*C_], [sa*S_, ca*S_, -sa*C_, ca*C_]])
ok("7. the three matrices printed in III.15g: the move = exp(-kc dt AA JJ), the coin = exp(a dt TT), and their product, entry by entry",
   np.allclose(move, expm(-0.7*AA@JJ)) and np.allclose(coin, expm(0.3*TT)) and np.allclose(coin@move, written) and np.allclose(written, Wk(0.7, 0.3)))
N_ = 7; th = 0.3; U2 = tick(N_, th); big = np.kron(np.eye(2), U2)                 # the same tick on the original two and on the added two
ok("8. on the four detectors the trace is twice the master's: Tr = sum_j tr W_{k_j}^n = sum_j 4 cos(n vartheta_j) (7 sites, n = 1..9); small tick: "
   "sum_j vartheta_j/dt -> sum_k omega_k (ratio %.6f at dt = 1e-3 on 7 sites of spacing c dt)" %
   (sum(np.arccos(np.cos(1.3e-3)*np.cos(2*np.pi*j/7)) for j in range(7))/sum(np.hypot(1.3e-3, min(2*np.pi*j/7, 2*np.pi - 2*np.pi*j/7)) for j in range(7))),
   all(abs(np.trace(np.linalg.matrix_power(big, n)) - sum(np.trace(np.linalg.matrix_power(Wk(2*np.pi*j/N_, th), n)) for j in range(N_))) < 1e-9 for n in range(1, 10)))
print("ALL PASS" if ok_all else "SOME FAILED"); sys.exit(0 if ok_all else 1)
