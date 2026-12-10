"""What the flip does to each of the eight numbers of the frame, how they come back after two flips, the count 8 = 7 + 1, and what happens to
light's six numbers when they are read as six ENTRIES of the frame (24 Nov 2026).  Document's matrices.
M = s 1 + B.R + p w + E.A  (R = R_yz, R_zx, R_xy for B_x, B_y, B_z).   Reflection: T M T^-1.  Quarter-turn in the own plane: M R_yz.  Flip: T M T^-1 R_yz.
 1. the reflection: s, B kept; p, E reversed
 2. the quarter-turn: four pairs each turned a quarter-turn: (s, B_x), (p, E_x), (B_y, B_z), (E_y, E_z)
 3. the flip: (s, B_x) -> (-B_x, s); (p, E_x) -> (-E_x, p); (B_y, B_z) -> (-B_z, B_y); (E_y, E_z) -> (E_z, -E_y)
 4. two flips: all eight reversed, and that is the common turn of the four pairs by half a turn: -M = M e^(pi R_yz)
 5. 8 = 7 + 1: the common angle of the four pairs (M -> M e^(theta R_yz)) changes none of the two-sided things M Mbar, M R_yz Mbar, M M^T (the column times its own row), M A_x M^T;
    their rate of change with the eight numbers has rank 7
 6. Sigma = M R_yz Mbar alone has rank 6: besides the common angle it misses the boost along the normal of the own plane, M -> M e^(alpha A_x)
 7. the six read as ENTRIES of the frame, wave along x (the normal of the own plane), s = p = 0: one flip gives light going back with E and B turned a
    quarter-turn about x; two flips give minus the wave (the polarization turned half a turn).  Not +1
 8. the same for a wave along z: one flip puts weight on s and p: it is no longer six numbers
 9. the six acted on from both sides (N -> T N T^-1), any direction: E reversed, B kept, s = p = 0 stay; two flips +N
10. with no flip rate and no wall the two readings cannot be told apart: M -> M X (any fixed X on the right) sends solutions of the streaming line to solutions
"""
import numpy as np
from scipy.linalg import expm
rng=np.random.default_rng(4); fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float)
A=[Ax,Ay,Az]; I4=np.eye(4); w=Ax@Ay@Az; R=[w@Ax,w@Ay,w@Az]; Ti=np.linalg.inv(T); Ryz=R[0]; B8=[I4]+R+[w]+A
names=["s","B_x","B_y","B_z","p","E_x","E_y","E_z"]
def num(M): return np.array([np.trace(X.T@M)/4 for X in B8])
def frame(c): return sum(a*X for a,X in zip(c,B8))
def bar(M): return T@M.T@Ti
c=rng.normal(size=8); M=frame(c); s,Bx,By,Bz,p,Ex,Ey,Ez=c
refl=num(T@M@Ti); quart=num(M@Ryz); flip=num(T@M@Ti@Ryz); twice=num(T@(T@M@Ti@Ryz)@Ti@Ryz)
ok("1. reflection: (s, B, p, E) -> (s, B, -p, -E)", np.allclose(refl,[s,Bx,By,Bz,-p,-Ex,-Ey,-Ez]))
ok("2. quarter-turn: (s, B_x) -> (-B_x, s); (p, E_x) -> (E_x, -p); (B_y, B_z) -> (-B_z, B_y); (E_y, E_z) -> (-E_z, E_y)", np.allclose(quart,[-Bx,s,-Bz,By,Ex,-p,-Ez,Ey]))
ok("3. flip: (s, B_x) -> (-B_x, s); (p, E_x) -> (-E_x, p); (B_y, B_z) -> (-B_z, B_y); (E_y, E_z) -> (E_z, -E_y)", np.allclose(flip,[-Bx,s,-Bz,By,-Ex,p,Ez,-Ey]))
ok("4. two flips: all eight reversed; -M = M e^(pi R_yz)", np.allclose(twice,-c) and np.allclose(M@expm(np.pi*Ryz),-M))
def two_sided(c_):
    M_=frame(c_); return np.concatenate([(M_@bar(M_)).ravel(),(M_@Ryz@bar(M_)).ravel(),(M_@M_.T).ravel(),(M_@Ax@M_.T).ravel()])
def sig(c_):
    M_=frame(c_); return (M_@Ryz@bar(M_)).ravel()
def jac(fn,c_,h=1e-6): return np.array([(fn(c_+h*e)-fn(c_-h*e))/(2*h) for e in np.eye(8)]).T
th=0.6; Mg=M@expm(th*Ryz); chg=max(np.max(np.abs(X1-X2)) for X1,X2 in ((Mg@bar(Mg),M@bar(M)),(Mg@Ryz@bar(Mg),M@Ryz@bar(M)),(Mg@Mg.T,M@M.T),(Mg@Ax@Mg.T,M@Ax@M.T)))
r_all=np.linalg.matrix_rank(jac(two_sided,c),tol=1e-6)
ok("5. common turn of the four pairs by 0.6: the two-sided things change by %.0e; their rate of change with the eight numbers has rank %d"%(chg,r_all), chg<1e-12 and r_all==7)
J=jac(sig,c); r_s=np.linalg.matrix_rank(J,tol=1e-6); k1=num(M@Ryz); k2=num(M@Ax); al=0.5; Mb=M@expm(al*Ax)
cur=lambda c_: (frame(c_)@frame(c_).T).ravel(); r_c=np.linalg.matrix_rank(np.vstack([jac(sig,c),jac(cur,c)]),tol=1e-6)
ok("5b. Sigma together with M M^T: rank %d; M M^T changes under the boost along the normal by %.2f"%(r_c,np.max(np.abs(cur(num(M@expm(0.5*Ax)))-cur(c)))), r_c==7 and np.max(np.abs(cur(num(M@expm(0.5*Ax)))-cur(c)))>0.1)
ok("6. Sigma alone: rank %d; the two directions it does not see are M R_yz (the common angle) and M A_x (the boost along the normal): J k = %.0e, %.0e; Sigma(M e^(0.5 A_x)) - Sigma(M) = %.0e"
   %(r_s,np.max(np.abs(J@k1)),np.max(np.abs(J@k2)),np.max(np.abs(sig(num(Mb))-sig(c)))), r_s==6 and np.max(np.abs(J@k1))<1e-6 and np.max(np.abs(J@k2))<1e-6 and np.max(np.abs(sig(num(Mb))-sig(c)))<1e-12)
def as_wave(n,E):                                                       # the six entries of a wave going along n
    B=np.cross(n,E); return frame([0,*B,0,*E])
nx=np.array([1.,0,0]); E=np.array([0,0.8,-0.3]); Mw=as_wave(nx,E); f1=num(T@Mw@Ti@Ryz); f2=num(T@(T@Mw@Ti@Ryz)@Ti@Ryz)
E1=f1[5:8]; B1=f1[1:4]
ok("7. entries of the frame, wave along x, E = %s: one flip -> s, p = %.0e, %.0e; E = %s (a quarter-turn about x, reversed), B = %s = (-n) x E; two flips -> minus the wave"
   %(E,f1[0],f1[4],np.round(E1,2),np.round(B1,2)), abs(f1[0])<1e-12 and abs(f1[4])<1e-12 and np.allclose(B1,np.cross(-nx,E1)) and abs(E1@E)<1e-12 and np.allclose(f2,-num(Mw)))
nz=np.array([0,0,1.]); E=np.array([0.8,-0.3,0]); Mz=as_wave(nz,E); g1=num(T@Mz@Ti@Ryz)
ok("8. entries of the frame, wave along z, E = %s: one flip -> s = %.2f, p = %.2f: no longer six numbers"%(E,g1[0],g1[4]), abs(g1[0])>0.1 and abs(g1[4])>0.1)
h1=num(T@Mz@Ti); h2=num(T@(T@Mz@Ti)@Ti)
ok("9. the six acted on from both sides, the same wave along z: E -> %s, B kept, s = p = 0; twice: +N"%np.round(h1[5:8],2),
   np.allclose(h1[5:8],-E) and np.allclose(h1[1:4],np.cross(nz,E)) and abs(h1[0])+abs(h1[4])<1e-12 and np.allclose(h2,num(Mz)))
X=rng.normal(size=(4,4)); kv=rng.normal(size=3); G=-sum(k*a for k,a in zip(kv,A))            # streaming on a pattern: dM/dt = G M (per unit of i)
ok("10. streaming acts on the left only: G (M X) = (G M) X for any fixed X on the right", np.allclose(G@(M@X),(G@M)@X))
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
