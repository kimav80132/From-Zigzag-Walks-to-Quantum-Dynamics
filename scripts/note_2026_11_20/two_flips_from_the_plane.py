"""Can "two flips = -1" be deduced, starting from the plane across the motion and from light? (21 Nov 2026.)
One set of four real counters, IV.4's matrices, c = 1.  Beam along z: up column (u1, u4), down column (u2, u3).
 1. in these columns: A_x and A_y swap the columns by the reflections m(0), m(45 deg); a turn about z by theta turns each column by theta/2
 2. ALL real 4x4 matrices K that anticommute with A_x, A_y, A_z (= speed c in every direction, IV.1): a two-parameter family, K = p T + q omega T
 3. each of them, between the columns: up <- down is r R(delta) (a turn of the arrow, no axis in the plane), down <- up is -r R(-delta);
    so there and back is -r^2: K^2 = -(p^2 + q^2), never positive.  T^2 = -1 is forced, not asked for
 4. T itself: the same quarter-turn both ways; omega T: +1 one way, -1 the other
 5. two flips = -1 on the column = what one full turn about the motion does (e^{pi R_xy} = -1); the marked direction w is back
 6. the flip on the column's frame: T: j -> -j, w -> -w, n kept;  omega T: j -> -j, w kept, n -> -n
 7. light at a mirror facing the beam (E' = -E(-z), B' = B(-z)): a solution of Maxwell, E + E' = 0 on the mirror, ray reversed, E reversed, B kept;
    in the columns e_dn' = -e_up: a half-turn of light's arrow, twice the walker's quarter-turn
 8. with a rate: (-A_z d_z + a K)^2 = d_z^2 - a^2 for the whole family: w^2 = k^2 + a^2 (mass).  In 1+1 with two counters the algebra alone allows
    K = [[0,1],[1,0]], K^2 = +1, w^2 = k^2 - a^2 (growth, count not kept): there the -1 has to be asked for (III.6); with four real counters it cannot fail
"""
import numpy as np
from scipy.linalg import expm, null_space
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
rng=np.random.default_rng(5)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4)
A=[Ax,Ay,Az]; om=Ax@Ay@Az; oT=om@T; Rxy=Ax@Ay
up,dn=[0,3],[1,2]
blk=lambda M,rows,cols: M[np.ix_(rows,cols)]
m=lambda b: np.array([[np.cos(2*b),np.sin(2*b)],[np.sin(2*b),-np.cos(2*b)]]); Rot=lambda t: np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
th=0.7; S=expm(th/2*Rxy); angs=[np.arctan2(blk(S,c,c)[1,0],blk(S,c,c)[0,0]) for c in (up,dn)]
ok("1. A_x: up <- down = m(0) (%.0e), down <- up = m(0) (%.0e); A_y: m(45 deg) both ways (%.0e); nothing inside a column (%.0e). A turn about z by %.1f turns the up column by %+.2f and the down column by %+.2f"
   %(np.abs(blk(Ax,up,dn)-m(0)).max(),np.abs(blk(Ax,dn,up)-m(0)).max(),max(np.abs(blk(Ay,up,dn)-m(np.pi/4)).max(),np.abs(blk(Ay,dn,up)-m(np.pi/4)).max()),
     max(np.abs(blk(M,c,c)).max() for M in (Ax,Ay) for c in (up,dn)),th,angs[0],angs[1]),
   np.allclose(blk(Ax,up,dn),m(0)) and np.allclose(blk(Ax,dn,up),m(0)) and np.allclose(blk(Ay,up,dn),m(np.pi/4)) and abs(abs(angs[0])-th/2)<1e-12 and abs(abs(angs[1])-th/2)<1e-12)
# 2. solve K A + A K = 0 for the three A's: linear in the 16 entries of K
rows=[]
for Ak in A:
    L=np.zeros((16,16))
    for i in range(16):
        E=np.zeros(16); E[i]=1; K=E.reshape(4,4); L[:,i]=(K@Ak+Ak@K).reshape(16)
    rows.append(L)
NS=null_space(np.vstack(rows)); fam=np.array([T.reshape(16),oT.reshape(16)]).T
inside=np.linalg.matrix_rank(np.hstack([NS,fam]),tol=1e-10)
ok("2. real 4x4 matrices anticommuting with A_x, A_y, A_z: %d independent ones, and they are T and omega T (rank with those two added: %d)"%(NS.shape[1],inside), NS.shape[1]==2 and inside==2)
worst=0; worst2=0
for _ in range(20):
    p,q=rng.normal(size=2); K=p*T+q*oT; X=blk(K,up,dn); Y=blk(K,dn,up); r=np.hypot(p,q); de=np.arctan2(X[1,0],X[0,0])
    worst=max(worst,np.abs(X-r*Rot(de)).max(),np.abs(Y+r*Rot(-de)).max(),np.abs(blk(K,up,up)).max(),np.abs(blk(K,dn,dn)).max(),np.abs(K+K.T).max())
    worst2=max(worst2,np.abs(K@K+(p*p+q*q)*I4).max(),np.abs(Y@X+r*r*np.eye(2)).max())
ok("3. every one of them: up <- down = r R(delta), down <- up = -r R(-delta), antisymmetric (%.0e); there and back = -r^2, K^2 = -(p^2+q^2) (%.0e)"%(worst,worst2), worst<1e-13 and worst2<1e-13)
XT,YT=blk(T,up,dn),blk(T,dn,up); Xo,Yo=blk(oT,up,dn),blk(oT,dn,up)
ok("4. T: up <- down = R(%+.0f deg), down <- up = R(%+.0f deg): the same quarter-turn both ways. omega T: up <- down = %+.0f, down <- up = %+.0f (times 1)"
   %(np.degrees(np.arctan2(XT[1,0],XT[0,0])),np.degrees(np.arctan2(YT[1,0],YT[0,0])),Xo[0,0],Yo[0,0]),
   np.allclose(XT,YT) and np.allclose(XT@XT,-np.eye(2)) and np.allclose(Xo,-Yo) and np.allclose(abs(Xo),np.eye(2)))
def frame(u):
    r=u@u; j=np.array([u@M@u for M in A])/r; w=np.array([u@M@T@u for M in A])/r; return j,w,np.cross(j,w)
u=rng.normal(size=4); j,w,n=frame(u); j2,w2,n2=frame(T@T@u)
ok("5. T T = -1 (%.0e) = a full turn about the motion, e^{pi R_xy} = -1 (%.0e); the frame after two flips is the frame before (%.0e)"
   %(np.abs(T@T+I4).max(),np.abs(expm(np.pi*Rxy)+I4).max(),max(np.abs(j2-j).max(),np.abs(w2-w).max(),np.abs(n2-n).max())), np.allclose(T@T,-I4) and np.allclose(expm(np.pi*Rxy),-I4))
jT,wT,nT=frame(T@u); jo,wo,no=frame(oT@u)
ok("6. T: j -> -j (%.0e), w -> -w (%.0e), n kept (%.0e).  omega T: j -> -j (%.0e), w kept (%.0e), n -> -n (%.0e)"
   %(np.abs(jT+j).max(),np.abs(wT+w).max(),np.abs(nT-n).max(),np.abs(jo+j).max(),np.abs(wo-w).max(),np.abs(no+n).max()),
   max(np.abs(jT+j).max(),np.abs(wT+w).max(),np.abs(nT-n).max(),np.abs(jo+j).max(),np.abs(wo-w).max(),np.abs(no+n).max())<1e-12)
# 7. light. incoming wave up z, any polarization: E = (f(z-t), g(z-t), 0), B = z x E = (-g, f, 0)
k1,k2,p1,p2,a1,a2=1.3,0.7,0.4,1.9,0.8,-0.5
f=lambda s: a1*np.cos(k1*s+p1); g=lambda s: a2*np.sin(k2*s+p2)
Ein=lambda z,t: np.array([f(z-t),g(z-t),0]); Bin=lambda z,t: np.array([-g(z-t),f(z-t),0])
Ere=lambda z,t: -Ein(-z,t); Bre=lambda z,t: Bin(-z,t)
def resid(E,B,z,t,d=1e-5):
    dE=(E(z,t+d)-E(z,t-d))/(2*d); dB=(B(z,t+d)-B(z,t-d))/(2*d); dzE=(E(z+d,t)-E(z-d,t))/(2*d); dzB=(B(z+d,t)-B(z-d,t))/(2*d)
    curl=lambda dz: np.array([-dz[1],dz[0],0])                                  # curl of a field depending on z only
    return max(np.abs(dE-curl(dzB)).max(),np.abs(dB+curl(dzE)).max())
z0,t0=0.37,0.9; col=lambda E,B,s: np.array([E[0]+s*B[1],E[1]-s*B[0]])
eup=col(Ein(-z0,t0),Bin(-z0,t0),+1); edn=col(Ere(z0,t0),Bre(z0,t0),-1)
Sin=np.cross(Ein(0,t0),Bin(0,t0)); Sre=np.cross(Ere(0,t0),Bre(0,t0))
ok("7. the mirrored wave obeys Maxwell (%.0e, incoming %.0e); on the mirror E + E' = %.0e; there E' = -E, B' = B, E' x B' = -(E x B) (%.0e); the reflected wave has no up column (%.0e) and its down column is -1 times the incoming up column (%.0e)"
   %(resid(Ere,Bre,z0,t0),resid(Ein,Bin,z0,t0),np.abs(Ein(0,t0)+Ere(0,t0)).max(),np.abs(Sin+Sre).max(),np.abs(col(Ere(z0,t0),Bre(z0,t0),+1)).max(),np.abs(edn+eup).max()),
   resid(Ere,Bre,z0,t0)<1e-8 and np.abs(Ein(0,t0)+Ere(0,t0)).max()<1e-15 and np.abs(Sin+Sre).max()<1e-15 and np.abs(col(Ere(z0,t0),Bre(z0,t0),+1)).max()<1e-15 and np.abs(edn+eup).max()<1e-15)
a_,k_=0.6,1.1; worst=0
for _ in range(10):
    p,q=rng.normal(size=2); r=np.hypot(p,q); K=(p*T+q*oT)/r; G=-1j*k_*Az+a_*K; worst=max(worst,np.abs(G@G+(k_**2+a_**2)*I4).max())
K2=np.array([[0,1.],[1,0]]); D2=np.diag([1.,-1]); G2=-1j*k_*D2+a_*K2
ok("8. (-A_z d_z + a K)^2 = d_z^2 - a^2 for the whole family (%.0e): w^2 = k^2 + a^2. Two counters in 1+1: K = [[0,1],[1,0]] anticommutes with diag(1,-1) (%s), K^2 = +1, square = -(k^2 - a^2) (%.0e): growth, and K is symmetric (count not kept)"
   %(worst,np.allclose(K2@D2+D2@K2,0),np.abs(G2@G2+(k_**2-a_**2)*np.eye(2)).max()), worst<1e-13 and np.allclose(K2@D2+D2@K2,0) and np.abs(G2@G2+(k_**2-a_**2)*np.eye(2)).max()<1e-13)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
