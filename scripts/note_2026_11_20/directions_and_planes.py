"""Why is a direction matrix tied to the plane across its line?  Do two runs give a turn = a change of polarization, and does the flip make the
arrow across the motion into the spin axis?  (21 Nov 2026.)   c = 1.  One set of four real counters; then the eight X = (u, v).
 1. "(n.A)^2 = identity for every line n" (each counter goes up or down every line) is the same as: squares identity and A_k A_l = -A_l A_k
 2. A_x A_y = omega A_z (and cyclic), omega = A_x A_y A_z commutes with the three A's, omega^2 = -identity:
    the turn in the plane across a line = omega times the direction matrix of the line.  On a column going up the line n: (n.R) u = omega u
 3. the run along n is e^{-eta (n.A)/2}; runs x, y, -x, -y of size eps on a beam along z: direction back, column = e^{(eps^2/2) omega} column,
    the arrow w across the motion turned by eps^2
 4. this is relativity's own rule: with K_k = -A_k/2 (runs) and L_k = R_k/2 (turns), all nine brackets equal those of the 4x4 Lorentz matrices
 5. light: i d_t F = (S.k) F for F = E + iB; S.n is light's direction matrix and its run generator (checked against the usual rule for E, B);
    [S_x, S_y] = i S_z: two runs give a turn for light too.  But (S.n)^2 = identity - n n^T: three values +1, 0, -1; the idle one is the part along n
 6. the column's frame: n_k = u.A_k omega T u / u.u.  The flip keeps n; the flow direction j goes round n at the rate 2a (radius c/2a)
 7. the eight at rest, X = (u, +-Tu): definite rate (T8 X = -+ J X), flows of the two sets opposite (total 0), and the spin vector
    X.(J R_k/2) X = +- (count/2) n_k: the spin axis is the arrow across the motion that the flip keeps
 8. without the flip the same column (u, +-Tu) has the same spin but its two sets fly apart at c along +-j: no rest
"""
import numpy as np
from scipy.linalg import expm
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
rng=np.random.default_rng(8)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4); Z4=np.zeros((4,4))
A=[Ax,Ay,Az]; om=Ax@Ay@Az; R=[Ay@Az,Az@Ax,Ax@Ay]; dot=lambda v,Ms: sum(v[k]*Ms[k] for k in range(3))
print("A_x A_y =\n",Rxy:=Ax@Ay,"\nomega =\n",om,"\nomega A_z =\n",om@Az)
w1=0
for _ in range(50):
    n=rng.normal(size=3); n/=np.linalg.norm(n); w1=max(w1,np.abs(dot(n,A)@dot(n,A)-I4).max())
ok("1. (n.A)^2 = identity for 50 random lines (%.0e); and conversely the cross term of (n_x A_x + n_y A_y)^2 is n_x n_y (A_x A_y + A_y A_x) = 0 (%.0e)"%(w1,np.abs(Ax@Ay+Ay@Ax).max()), w1<1e-13)
e2=max(np.abs(R[k]-om@A[k]).max() for k in range(3)); e2b=max(np.abs(om@M-M@om).max() for M in A)
n=rng.normal(size=3); n/=np.linalg.norm(n); P=(I4+dot(n,A))/2; u=P@rng.normal(size=4)
ok("2. R_yz = omega A_x, R_zx = omega A_y, R_xy = omega A_z (%.0e); omega commutes with the A's (%.0e), omega^2 = -identity (%.0e); on a column going up the line n, (n.R) u = omega u (%.0e)"
   %(e2,e2b,np.abs(om@om+I4).max(),np.abs(dot(n,R)@u-om@u).max()), e2<1e-15 and e2b<1e-15 and np.allclose(om@om,-I4) and np.abs(dot(n,R)@u-om@u).max()<1e-14)
def frame(u):
    r=u@u; j=np.array([u@M@u for M in A])/r; w=np.array([u@M@T@u for M in A])/r; return j,w,np.cross(j,w)
u=(I4+Az)/2@rng.normal(size=4); j0,w0,n0=frame(u); res=[]
for eps in (0.02,0.01,0.005):
    S=expm(eps/2*Ay)@expm(eps/2*Ax)@expm(-eps/2*Ay)@expm(-eps/2*Ax); u2=S@u; j2,w2,_=frame(u2)
    ang=np.arctan2(np.cross(w0,w2)@j0,w0@w2); ph=np.abs(u2/np.linalg.norm(u2)-expm(-(eps**2/2)*om)@u/np.linalg.norm(u)).max()
    res.append((np.linalg.norm(j2-j0)/eps**2,abs(ang)/eps**2,min(ph,np.abs(u2/np.linalg.norm(u2)-expm((eps**2/2)*om)@u/np.linalg.norm(u)).max())/eps**2))
ok("3. four small runs x, y, -x, -y of size eps = 0.02, 0.01, 0.005 on a beam along z: change of direction / eps^2 = %.3f, %.3f, %.3f (-> 0); turn of the arrow w / eps^2 = %.4f, %.4f, %.4f (-> 1); column = e^{+-(eps^2/2) omega} column, error / eps^2 = %.3f, %.3f, %.3f (-> 0)"
   %(res[0][0],res[1][0],res[2][0],res[0][1],res[1][1],res[2][1],res[0][2],res[1][2],res[2][2]), res[2][0]<0.02 and abs(res[2][1]-1)<0.01 and res[2][2]<0.02)
# 4. Lorentz 4x4 on (t, x, y, z): K_k = boost generator, L_k = rotation generator
def E(i,j):
    M=np.zeros((4,4)); M[i,j]=1; return M
Kv=[E(0,k)+E(k,0) for k in (1,2,3)]; Lv=[-(E(2,3)-E(3,2)),-(E(3,1)-E(1,3)),-(E(1,2)-E(2,1))]
com=lambda a,b: a@b-b@a
def brackets(K,L):
    out=[]
    for i in range(3):
        for j in range(3):
            if i==j: continue
            k=3-i-j; s=1 if (i,j,k) in ((0,1,2),(1,2,0),(2,0,1)) else -1
            out.append((com(K[i],K[j]),s,k,'KK')); out.append((com(L[i],K[j]),s,k,'LK')); out.append((com(L[i],L[j]),s,k,'LL'))
    return out
def structure(K,L):
    c={}
    for (M,s,k,typ) in brackets(K,L):
        tgt={'KK':L[k],'LK':K[k],'LL':L[k]}[typ]; c.setdefault(typ,set()).add(round(float(np.sum(M*tgt)/np.sum(tgt*tgt))*s,10))
        if not np.allclose(M,(np.sum(M*tgt)/np.sum(tgt*tgt))*tgt): c.setdefault('bad',set()).add(typ)
    return c
best=None
for sk in (1,-1):
    for sl in (1,-1):
        cw=structure([sk*M/2 for M in A],[sl*M/2 for M in R]); cv=structure(Kv,Lv)
        if cw==cv and 'bad' not in cw: best=(sk,sl,cw)
ok("4. runs K_k = %+d A_k/2, turns L_k = %+d R_k/2 have the same brackets as the 4x4 Lorentz matrices: [K,K] = %s L, [L,K] = %s K, [L,L] = %s L"
   %((best[0],best[1],sorted(best[2]['KK']),sorted(best[2]['LK']),sorted(best[2]['LL'])) if best else (0,0,'?','?','?')), best is not None)
# 5. light
eps3=np.zeros((3,3,3)); eps3[0,1,2]=eps3[1,2,0]=eps3[2,0,1]=1; eps3[0,2,1]=eps3[2,1,0]=eps3[1,0,2]=-1
Sm=[-1j*eps3[k] for k in range(3)]
k=rng.normal(size=3); F=rng.normal(size=3)+1j*rng.normal(size=3); e5a=np.abs(dot(k,Sm)@F-1j*np.cross(k,F)).max()
n=rng.normal(size=3); n/=np.linalg.norm(n); eta=0.8; v=np.tanh(eta)*n; g=np.cosh(eta); Ev,Bv=rng.normal(size=3),rng.normal(size=3)
par=lambda X: (X@n)*n
Eb=par(Ev)+g*((Ev-par(Ev))+np.cross(v,Bv)); Bb=par(Bv)+g*((Bv-par(Bv))-np.cross(v,Ev))
runs=[np.abs(expm(s*eta*dot(n,Sm))@(Ev+1j*Bv)-(Eb+1j*Bb)).max() for s in (1,-1)]
vals=np.sort(np.linalg.eigvalsh(dot(n,Sm)))
ok("5. light: (S.k) F = i k x F, so i d_t F = curl F = (S.k) F (%.0e); a run of rapidity eta along n is e^{+-eta S.n} on F = E + iB (%.0e, against the usual rule for E and B); [S_x,S_y] = i S_z (%.0e); values of S.n: %s; (S.n)^2 = identity - n n^T (%.0e)"
   %(e5a,min(runs),np.abs(com(Sm[0],Sm[1])-1j*Sm[2]).max(),np.round(vals,12),np.abs(dot(n,Sm)@dot(n,Sm)-(np.eye(3)-np.outer(n,n))).max()),
   e5a<1e-14 and min(runs)<1e-13 and np.allclose(vals,[-1,0,1]) and np.abs(dot(n,Sm)@dot(n,Sm)-(np.eye(3)-np.outer(n,n))).max()<1e-14)
# 6. frame and the flip
u=rng.normal(size=4); j,w,nn=frame(u); nform=np.array([u@M@om@T@u for M in A])/(u@u); a=0.9; ts=np.linspace(0,2.0,9); worst=0
for t in ts:
    jt,wt,nt=frame(expm(a*t*T)@u); worst=max(worst,np.abs(nt-nn).max(),min(np.abs(jt-(np.cos(2*a*t)*j+s*np.sin(2*a*t)*w)).max() for s in (1,-1)))
ok("6. n = j x w = u.A omega T u / u.u (%.0e); under the flip e^{atT}: n kept and j = cos(2at) j0 +- sin(2at) w0 (%.0e): the flow goes round n at the rate 2a, a circle of radius c/2a"
   %(np.abs(nform-nn).max(),worst), np.abs(nform-nn).max()<1e-13 and worst<1e-12)
# 7. the eight
blk=lambda M: np.block([[M,Z4],[Z4,M]]); A8=[blk(M) for M in A]; T8=blk(T); R8=[blk(M) for M in R]; J8=np.block([[Z4,-I4],[I4,Z4]])
out=[]
for sg in (1,-1):
    X=np.concatenate([u,sg*T@u]); cnt=X@X; flow=np.array([X@M@X for M in A8]); spin=np.array([X@(J8@M/2)@X for M in R8])
    ju=np.array([u@M@u for M in A]); jv=np.array([(sg*T@u)@M@(sg*T@u) for M in A])
    out.append((np.abs(T8@X+sg*J8@X).max(),np.abs(flow).max(),np.abs(ju+jv).max(),spin/(cnt/2),sg))
e7=max(max(o[0],o[1],o[2]) for o in out); al=[min(np.abs(o[3]-s*nn).max() for s in (1,-1)) for o in out]; opp=np.abs(out[0][3]+out[1][3]).max()
ok("7. X = (u, +-Tu): T8 X = -+ J X, total flow 0, the two sets flow oppositely (%.0e); spin vector X.(J R/2)X = +-(count/2) n (%.0e), opposite for the two signs (%.0e): spin 1/2 per unit count, along the arrow the flip keeps"
   %(e7,max(al),opp), e7<1e-13 and max(al)<1e-13 and opp<1e-13)
X=np.concatenate([u,T@u]); t=0.7; Xt=expm(a*t*T8)@X; sp0=np.array([X@(J8@M/2)@X for M in R8]); spt=np.array([Xt@(J8@M/2)@Xt for M in R8])
ok("8. with the flip the uniform column keeps its spin vector (%.0e) while each set's flow turns; without it the two sets move apart at c along +-j (flows of the sets: +j and -j, |j| = count of the set: %.0e)"
   %(np.abs(spt-sp0).max(),abs(np.linalg.norm([u@M@u for M in A])-u@u)), np.abs(spt-sp0).max()<1e-12 and abs(np.linalg.norm([u@M@u for M in A])-u@u)<1e-12)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
