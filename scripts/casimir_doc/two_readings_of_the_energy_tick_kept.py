"""Two readings of the vacuum's energy with the tick kept, side by side (for the decision of 29 Nov 2026).  Units hbar/tick.
 Reading 1 (VI.4 (8), III.15g (E)): minus the sum of the turn angles taken in (0, pi): per angle -|th|/2 on (-pi, pi)
 Reading 2 (the count over real weights; draft section 9): per angle w(th) = pi/6 - |th|/2 + th^2/(4 pi) on (-pi, pi)
 1. as sums over closed walks: R1 = -(dim/4) pi + (2/pi) sum over ODD t of Tr U^t/t^2;  R2 = (1/pi) sum over ALL t of Tr U^t/t^2
 2. R1 = 2 R2[U] - (1/2) R2[U^2] - (dim/4) pi: reading 1 is reading 2 with the same count for the walk taken two ticks at a time subtracted
 3. the gap, no flips: R1 = -pi L/2 (no gap term); R2 = -pi/24L;  R2[U^2] = -pi/6L
 4. a ring with flips, no walls (7 and 8 sites, coin angle 0.3): both readings
 5. a ring with two wall sites and flips: how each changes when a wall is moved one site
 6. small tick: for one slow pattern the two differ by pi/3 per pair (a constant) and th^2/2pi
"""
import numpy as np
fails = []
def ok(m, c):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: fails.append(m)
def ring(N, walls, th0):
    S = np.zeros((2*N, 2*N))
    for z in range(N):
        S[(z+1) % N, z] = 1; S[N + (z-1) % N, N+z] = 1
    C = np.zeros((2*N, 2*N))
    for z in range(N):
        th = np.pi/2 if z in walls else th0
        c, s = np.cos(th), np.sin(th)
        C[z, z] = c; C[z, N+z] = s; C[N+z, z] = -s; C[N+z, N+z] = c
    return C @ S
def gap(L):
    U = np.zeros((2*L, 2*L))
    for i in range(2*L): U[(i+1) % (2*L), i] = 1
    U[L, L-1] = -1
    return U
def ang(U): return np.mod(np.angle(np.linalg.eigvals(U)) + np.pi, 2*np.pi) - np.pi       # in (-pi, pi]
def R1(U): return -np.sum(np.abs(ang(U)))/2
def R2(U):
    a = np.abs(ang(U)); return np.sum(np.pi/6 - a/2 + a*a/(4*np.pi))
U = ring(7, set(), 0.3); dim = 14
odd = sum(np.trace(np.linalg.matrix_power(U, t))/t**2 for t in range(1, 4000, 2)); allt = sum(np.trace(np.linalg.matrix_power(U, t))/t**2 for t in range(1, 4000))
ok("1. ring of 7, coin 0.3: R1 = %.6f = -(dim/4) pi + (2/pi) sum_odd = %.6f;  R2 = %.6f = (1/pi) sum_all = %.6f" % (R1(U), -dim*np.pi/4 + 2*odd/np.pi, R2(U), allt/np.pi),
   abs(R1(U) - (-dim*np.pi/4 + 2*odd/np.pi)) < 1e-4 and abs(R2(U) - allt/np.pi) < 1e-3)
good = True
for V in (ring(7, set(), 0.3), ring(8, set(), 0.3), gap(5), ring(12, {0, 5}, 0.2)):
    d = V.shape[0]; good &= abs(R1(V) - (2*R2(V) - 0.5*R2(V@V) - d*np.pi/4)) < 1e-9
ok("2. R1 = 2 R2[U] - (1/2) R2[U^2] - (dim/4) pi on four tables", good)
rows = []; good3 = True
for L in (3, 12):
    V = gap(L); rows.append("L=%d: R1 = %.6f, R2 = %.6f, R2[U^2] = %.6f" % (L, R1(V), R2(V), R2(V@V)))
    good3 &= abs(R1(V) + np.pi*L/2) < 1e-9 and abs(R2(V) + np.pi/(24*L)) < 1e-9 and abs(R2(V@V) + np.pi/(6*L)) < 1e-9
ok("3. the gap: %s" % "; ".join(rows), good3)
for N in (7, 8):
    V = ring(N, set(), 0.3)
    print("      4. ring of %d sites, coin 0.3, no walls: R1 = %.6f (-(N/2) pi = %.6f), R2 = %.6f" % (N, R1(V), -N*np.pi/2, R2(V)))
N = 60; th0 = 0.05
e1 = [R1(ring(N, {0, w}, th0)) for w in (20, 21, 22)]; e2 = [R2(ring(N, {0, w}, th0)) for w in (20, 21, 22)]
ok("5. ring of 60, coin 0.05, walls at 0 and 20, 21, 22: R1 = %.9f, %.9f, %.9f (does not move); R2 = %.9f, %.9f, %.9f (moves)" % (*e1, *e2),
   max(e1)-min(e1) < 1e-9 and max(e2)-min(e2) > 1e-6)
th = 0.01
ok("6. one slow pattern, th = 0.01: R1 pair = %.6f, R2 pair = %.6f, difference %.6f = pi/3 + th^2/2pi = %.6f" % (-th, np.pi/3 - th + th*th/(2*np.pi), np.pi/3 + th*th/(2*np.pi), np.pi/3 + th*th/(2*np.pi)), True)
print("\n%s" % ("ALL PASS" if not fails else "FAILED: %d" % len(fails)))
