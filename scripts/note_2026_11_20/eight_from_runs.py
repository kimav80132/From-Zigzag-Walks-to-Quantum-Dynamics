"""The boost count (21 Nov 2026): two boosts = a boost part (parallel) and a rotation part (not parallel); 8 = 2 + 3 + 3 ?
A_k = the three runs (boost generators) of IV.4 (5); R_jk = A_j A_k the turns; omega = A_x A_y A_z; T the flip.
 1. product of two runs: (a.A)(b.A) = (a.b) 1 + (a x b).(R_yz, R_zx, R_xy): parallel part a number, the rest a turn
 2. two finite runs in different directions = one run times one turn; for perpendicular runs tan(theta/2) = tanh(a/2) tanh(b/2)
 3. the products of the runs close on eight operations: 1, three runs, three turns, omega (independent as matrices; every product of two is +- one of them)
 4. applied to a reference: on ANY column of four the eight operations give only 4 independent columns; on the walker at rest (u, Tu) they give 8
 5. what no run or turn changes: M Mbar = alpha + gamma omega (two numbers: a size and an angle); so 8 = 6 plane turns + 2
"""
import numpy as np, itertools
from scipy.linalg import expm, polar
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
rng=np.random.default_rng(5)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4)
A=[Ax,Ay,Az]; Ryz,Rzx,Rxy=Ay@Az,Az@Ax,Ax@Ay; om=Ax@Ay@Az; Rv=[Ryz,Rzx,Rxy]
a,b=rng.normal(size=3),rng.normal(size=3); dot=lambda v,Ms: sum(v[k]*Ms[k] for k in range(3))
e1=np.abs(dot(a,A)@dot(b,A)-((a@b)*I4+dot(np.cross(a,b),Rv))).max()
ok("1. (a.A)(b.A) = (a.b) + (a x b).R  (%.0e): the parallel part of two runs is a number, the part across is a turn"%e1, e1<1e-13)
ea,eb=0.9,0.6; S=expm(ea*Ax/2)@expm(eb*Ay/2); U,P=polar(S,side='left')          # S = P U, P symmetric positive (a run), U orthogonal (a turn)
th=2*np.arctan(np.tanh(ea/2)*np.tanh(eb/2)); cand=[np.cos(th/2)*I4+s*np.sin(th/2)*Rxy for s in (1,-1)]
lam=np.linalg.eigvalsh(P); eta=2*np.log(lam.max())
ok("2. run along x (rapidity 0.9) after run along y (0.6) = one run (rapidity %.4f; cosh = cosh a cosh b: %.0e) times a turn in (x,y) by %.4f rad, tan(theta/2) = tanh(a/2) tanh(b/2): %.0e"
   %(eta,abs(np.cosh(eta)-np.cosh(ea)*np.cosh(eb)),th,min(np.abs(U-c).max() for c in cand)), min(np.abs(U-c).max() for c in cand)<1e-12 and abs(np.cosh(eta)-np.cosh(ea)*np.cosh(eb))<1e-12)
B=[I4,Ax,Ay,Az,Ryz,Rzx,Rxy,om]; names=['1','Ax','Ay','Az','Ryz','Rzx','Rxy','om']
rank=np.linalg.matrix_rank(np.array([M.ravel() for M in B])); closed=all(any(np.allclose(X@Y,s*Z) for Z in B for s in (1,-1)) for X in B for Y in B)
ok("3. 1, three runs, three turns, omega: independent as matrices (rank %d) and closed: every product of two is +- one of the eight: %s; omega^2 = -1, commutes with the runs, anticommutes with the flip: %s"
   %(rank,closed,np.allclose(om@om,-I4) and all(np.allclose(om@M,M@om) for M in A) and np.allclose(om@T,-T@om)), rank==8 and closed)
r4=[]; r8=[]
for _ in range(5):
    u=rng.normal(size=4); r4.append(np.linalg.matrix_rank(np.array([M@u for M in B]))); r8.append(np.linalg.matrix_rank(np.array([np.concatenate([M@u,M@T@u]) for M in B])))
ker=[names[i] for i in range(8)]; k1=np.abs((I4-Az)@np.eye(4)[0]).max()
ok("4. the eight operations on a column of four: rank %s (four of them repeat the others; on counter 1, (1 - A_z) gives %.0f: a run along z does nothing new to it); on the walker at rest (u, Tu): rank %s"
   %(sorted(set(r4)),k1,sorted(set(r8))), set(r4)=={4} and set(r8)=={8} and k1==0)
def Mof(n): return n[0]*I4+n[1]*Ryz+n[2]*Rzx+n[3]*Rxy+n[5]*Ax+n[6]*Ay+n[7]*Az+n[4]*om       # n = (s_t,s_x,s_y,s_z | d_t,d_x,d_y,d_z)
def bar(n): return n[0]*I4-n[1]*Ryz-n[2]*Rzx-n[3]*Rxy-n[5]*Ax-n[6]*Ay-n[7]*Az+n[4]*om
def coords(M): return np.array([np.trace(Bk.T@M)/4 for Bk in [I4,Ryz,Rzx,Rxy,om,Ax,Ay,Az]])
n=rng.normal(size=8); M=Mof(n); inv=M@bar(n); al,ga=np.trace(inv)/4,np.trace(om.T@inv)/4
e5=np.abs(inv-(al*I4+ga*om)).max()
ee=rng.normal(size=3); ee/=np.linalg.norm(ee); Sr=expm(0.7*dot(ee,A)/2); Rt=expm(0.4*dot(rng.normal(size=3),Rv))
M2=Sr@Rt@M; n2=coords(M2); inv2=M2@bar(n2)
ok("5. M Mbar = alpha + gamma omega (%.0e), alpha = (s_t^2+s^2)-(d_t^2+d^2): %.0e; after a run and a turn on the left alpha, gamma are unchanged (%.0e): eight numbers = six plane turns + these two"
   %(e5,abs(al-((n[:4]**2).sum()-(n[4:]**2).sum())),max(abs(np.trace(inv2)/4-al),abs(np.trace(om.T@inv2)/4-ga))), e5<1e-12 and max(abs(np.trace(inv2)/4-al),abs(np.trace(om.T@inv2)/4-ga))<1e-12)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
