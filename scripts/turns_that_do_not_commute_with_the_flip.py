"""Kind 2: the turns of the walker's eight detectors that commute with the three runs but NOT with the flip.
Document's matrices (IV.4b, IV.5a, IV.5b (10)). X = (u1..u4 | v1..v4). Frame M(X): a run is A_k M (left), the walker's own turn J is M R_yz (right)."""
import numpy as np, itertools
ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name)
Ax = np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0.]]); Ay = np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0.]])
Az = np.diag([1.,-1,-1,1]); T = np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0.]])
Ryz, Rzx, Rxy, Om = Ay@Az, Az@Ax, Ax@Ay, Ax@Ay@Az
Z4 = np.zeros((4,4)); blk = lambda P: np.block([[P, Z4],[Z4, P]])
AX, AY, AZ, TT = blk(Ax), blk(Ay), blk(Az), blk(T); J = np.block([[Z4, -np.eye(4)],[np.eye(4), Z4]]); K = np.diag([1.]*4+[-1.]*4)
def frame(X):
    u1,u2,u3,u4,v1,v2,v3,v4 = X
    return np.array([[u1,v4,-v1,-u4],[u2,-v3,-v2,u3],[u3,v2,-v3,-u2],[u4,-v1,-v4,u1]])
def unframe(M): return np.concatenate([M[:,0], -M[:,2]])
def right(G):                       # 8x8 matrix of X -> X' with frame(X') = frame(X) G
    return np.array([unframe(frame(e)@G) for e in np.eye(8)]).T
def left(G): return np.array([unframe(G@frame(e)) for e in np.eye(8)]).T
check("0. the frame reproduces the document's rules: A_k M is the run, M R_yz is J, M A_z is K; M G stays a frame for the eight products",
      all(np.allclose(left(a), b) for a, b in ((Ax,AX),(Ay,AY),(Az,AZ))) and np.allclose(right(Ryz), J) and np.allclose(right(Az), K)
      and all(np.allclose(frame(unframe(frame(e)@G)), frame(e)@G) for e in np.eye(8) for G in (Ryz,Rzx,Rxy,Om,Ax,Ay,Az)))
names = ['R_yz (= J)', 'R_zx', 'R_xy', 'Omega', 'A_x', 'A_y', 'A_z (= K)']
RG = dict(zip(names, map(right, (Ryz,Rzx,Rxy,Om,Ax,Ay,Az))))
com = lambda P, Q: P@Q - Q@P; anti = lambda P, Q: P@Q + Q@P
check("1. all seven right multiplications commute with the three runs", all(np.allclose(com(G, A), 0) for G in RG.values() for A in (AX,AY,AZ)))
rot = [n for n in names if np.allclose(RG[n].T, -RG[n])]
check("2. four of them are turns (antisymmetric, square -1): %s" % rot, rot == names[:4] and all(np.allclose(RG[n]@RG[n], -np.eye(8)) for n in rot))
cf = {n: ('commutes' if np.allclose(com(RG[n], TT), 0) else 'anticommutes' if np.allclose(anti(RG[n], TT), 0) else 'neither') for n in names}
print("   with the flip:", cf)
check("3. of the four turns only J commutes with the flip; R_zx, R_xy and Omega ANTICOMMUTE with it", [cf[n] for n in names[:4]] == ['commutes','anticommutes','anticommutes','anticommutes'])
a_, b_, c_, w_ = (RG[n] for n in names[:4])
check("4. the three R's on the right close as rotations of three axes ([a,b] = 2c and cyclic) and Omega commutes with all three",
      np.allclose(com(a_, b_), 2*c_) and np.allclose(com(b_, c_), 2*a_) and np.allclose(com(c_, a_), 2*b_) and all(np.allclose(com(w_, g), 0) for g in (a_, b_, c_)))
# 5. all possible flips: real antisymmetric 8x8 F anticommuting with the three runs
idx = [(i, j) for i in range(8) for j in range(i+1, 8)]; basis = []
for (i, j) in idx:
    E = np.zeros((8, 8)); E[i, j], E[j, i] = 1, -1; basis.append(E)
rows = np.array([np.concatenate([anti(E, A).ravel() for A in (AX, AY, AZ)]) for E in basis]).T
sv = np.linalg.svd(rows, compute_uv=False); dim = int(np.sum(sv < 1e-10)) + (len(basis) - len(sv))
six = [TT, TT@w_, TT@b_, TT@c_, TT@RG['A_x'], TT@w_@a_]
cand = {'T': TT, 'T Omega': TT@w_, 'T R_zx': TT@b_, 'T R_xy': TT@c_}
allc = [TT@G for G in [np.eye(8)]+list(RG.values())]
good = [F for F in allc if np.allclose(F.T, -F) and all(np.allclose(anti(F, A), 0) for A in (AX, AY, AZ))]
rank = np.linalg.matrix_rank(np.array([F.ravel() for F in good]))
check("5. the possible flips (antisymmetric, anticommuting with the runs) are a space of dimension %d; flip x (right multiplication) gives %d of them, rank %d" % (dim, len(good), rank), dim == 6 and rank == 6)
th = 0.37
from scipy.linalg import expm
for n, G in (('Omega', w_), ('R_zx', b_), ('R_xy', c_)):
    Fn = expm(th*G)@TT@expm(-th*G)
    check("6. turning by %s takes the flip to cos(2 th) T - sin(2 th) T.%s: another flip of the SAME rate (square -1)" % (n, n),
          np.allclose(Fn, np.cos(2*th)*TT - np.sin(2*th)*TT@G) and np.allclose(Fn@Fn, -np.eye(8)))
check("6'. turning by J leaves the flip as it is", np.allclose(expm(th*a_)@TT@expm(-th*a_), TT))
lab = ['u1','u2','u3','u4','v1','v2','v3','v4']
def show(F): return ', '.join('%s->%s%s' % (lab[j], '-' if F[i, j] < 0 else '+', lab[i]) for j in range(8) for i in range(8) if abs(F[i, j]) > .5)
for n, F in cand.items(): print("   %-8s: %s" % (n, show(F)))
# 7. which turn is left free by each flip
for n, F in list(cand.items()):
    free = [m for m in names[:4] if np.allclose(com(RG[m], F), 0)]
    extra = [m for m in ('T Omega',) if False]
    print("   flip %-8s commutes with the turns: %s" % (n, free))
g = expm(0.6*b_); Fp = g@TT@g.T; Jp = g@a_@g.T
check("7. a turned flip is left alone by the turned J (g J g^-1), not by J itself", np.allclose(com(Jp, Fp), 0) and not np.allclose(com(a_, Fp), 0))
print("ALL PASS" if ok else "SOME FAILED")

# ---- added 16 Nov: handedness on the eight, for the backward reading of the usual weak field ----
ok = True
H = a_ @ w_                                   # J Omega
PL, PR = (np.eye(8) + H)/2, (np.eye(8) - H)/2
check("8. handedness: J Omega is symmetric with square +1, commutes with the three runs, and each of its two halves has 4 of the 8 dimensions",
      np.allclose(H, H.T) and np.allclose(H@H, np.eye(8)) and all(np.allclose(com(H, A), 0) for A in (AX, AY, AZ))
      and np.linalg.matrix_rank(PL) == 4 and np.linalg.matrix_rank(PR) == 4)
check("9. the flip takes one handedness to the other (T P = P' T), so a turn acting on ONE handedness cannot commute with the flip",
      np.allclose(TT@PL, PR@TT) and not np.allclose(com(PL@a_, TT), 0))
check("10. on one handedness the walker's own turn J and Omega are the same turn up to sign (J = -+ Omega there): IV.3's massless walker",
      np.allclose(PL@(a_ + w_), 0) or np.allclose(PL@(a_ - w_), 0))
print("ALL PASS (added checks)" if ok else "SOME FAILED (added checks)")
