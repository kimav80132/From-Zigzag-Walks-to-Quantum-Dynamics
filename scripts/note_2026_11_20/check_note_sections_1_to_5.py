"""Independent check of "The 3+1 walk on eight counters: derivations" (note of 19-20 Nov 2026), sections 1 to 5.
Written without the note's own scripts.  c = 1.
"""
import numpy as np, sympy as sp, itertools
from scipy.linalg import expm
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
rng=np.random.default_rng(1)
# ---------------- section 1 ----------------
ah=sp.Symbol('ah',positive=True); S2=sp.Matrix([[0,1],[1,0]]); A2=sp.diag(1,-1); T2=sp.Matrix([[0,1],[-1,0]])
coin=sp.simplify(sp.exp(-ah)*(sp.cosh(ah)*sp.eye(2)+sp.sinh(ah)*S2)); p=(1-sp.exp(-2*ah))/2
ok("1a. e^{-ah} e^{ah S} = [[1-p,p],[p,1-p]], p = (1-e^{-2ah})/2", sp.simplify((coin-sp.Matrix([[1-p,p],[p,1-p]])).applyfunc(lambda q: q.rewrite(sp.exp)))==sp.zeros(2,2)
   and sp.simplify((sp.exp(ah*S2)-(sp.cosh(ah)*sp.eye(2)+sp.sinh(ah)*S2)).applyfunc(lambda q: q.rewrite(sp.exp)))==sp.zeros(2,2))
N2=T2-A2
ok("1b. N = T - A = [[-1,1],[-1,1]], N^2 = 0; (1,-1)(1+ah N) = (1,-1); (1+ah N)^n = 1 + n ah N",
   N2==sp.Matrix([[-1,1],[-1,1]]) and N2*N2==sp.zeros(2,2) and sp.Matrix([[1,-1]])*(sp.eye(2)+ah*N2)==sp.Matrix([[1,-1]])
   and sp.expand((sp.eye(2)+ah*N2)**5-(sp.eye(2)+5*ah*N2))==sp.zeros(2,2))
# exact lattice relation at p = 11/100: run III.1's lattice walk in its own clock, then test the relation in t
pp=sp.Rational(11,100); f=pp/(1-pp); Tn=9
P={0:{(t,s):sp.Integer(0) for t in range(-Tn-2,Tn+3) for s in (0,1)}}; P[0][(0,0)]=sp.Rational(2,3); P[0][(1,1)]=sp.Rational(1,3); P[0][(-2,0)]=sp.Rational(1,5)
for x in range(0,6):
    P[x+1]={}
    for t in range(-Tn-2,Tn+3):
        g=lambda tt,s: P[x].get((tt,s),0)
        P[x+1][(t,0)]=(1-pp)*g(t-1,0)+pp*g(t+1,1); P[x+1][(t,1)]=pp*g(t-1,0)+(1-pp)*g(t+1,1)
bad=0
for x in range(0,5):
    for t in range(-4,5):
        lhs=sp.Matrix([P[x+1][(t,0)],P[x][(t+1,1)]]); rhs=sp.Matrix([[1-f,f],[-f,1+f]])*sp.Matrix([P[x][(t-1,0)],P[x+1][(t,1)]])
        bad+= (lhs!=rhs)
lam=sp.sqrt(1-2*pp); th=sp.asin(f)
fac=sp.diag(lam,1)*sp.Matrix([[sp.cos(th),sp.sin(th)],[-sp.sin(th),sp.cos(th)]])*sp.diag(1,1/lam)
ok("1c. lattice walk at p = 11/100, exact fractions: (P+(t,x+1), P-(t+1,x)) = [[1-f,f],[-f,1+f]] (P+(t-1,x), P-(t,x+1)) at 45 points: %d violations; "
   "= diag(lam,1) turn(theta) diag(1,1/lam), sin theta = f, lam = sqrt(1-2p): %s"%(bad,sp.simplify(fac-sp.Matrix([[1-f,f],[-f,1+f]]))==sp.zeros(2,2)),
   bad==0 and sp.simplify(fac-sp.Matrix([[1-f,f],[-f,1+f]]))==sp.zeros(2,2))
# ---------------- section 2 ----------------
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4); Z4=np.zeros((4,4))
ac=lambda X,Y: np.abs(X@Y+Y@X).max()
alg=max([np.abs(M@M-I4).max() for M in (Ax,Ay,Az)]+[ac(Ax,Ay),ac(Ax,Az),ac(Ay,Az),ac(Ax,T),ac(Ay,T),ac(Az,T),np.abs(T@T+I4).max()]
        +[np.abs(M-M.T).max() for M in (Ax,Ay,Az)]+[np.abs(T+T.T).max()])
sx=np.array([[0,1],[1,0.]]); sz=np.diag([1.,-1]); Z2=np.zeros((2,2)); I2=np.eye(2)
blocks=np.allclose(Az,np.block([[sz,Z2],[Z2,-sz]])) and np.allclose(T,np.block([[Z2,I2],[-I2,Z2]])) and np.allclose(Ax,np.block([[sx,Z2],[Z2,-sx]])) and np.allclose(Ay,np.block([[Z2,I2],[I2,Z2]]))
ok("2a. the four matrices: squares, anticommutators, symmetry (%.0e); block forms of steps 3-4: %s"%(alg,blocks), alg<1e-15 and blocks)
# step 4: all real symmetric M with MT+TM = 0, MAz+AzM = 0, M^2 = 1
m=sp.symbols('m0:10'); Ms=sp.Matrix(4,4,lambda i,j: m[[0,1,2,3,1,4,5,6,2,5,7,8,3,6,8,9][4*i+j]])
Ts=sp.Matrix(T.astype(int)); Azs=sp.Matrix(Az.astype(int))
lin=sp.solve(list(Ms*Ts+Ts*Ms)+list(Ms*Azs+Azs*Ms),m,dict=True)[0]; Mr=Ms.subs(lin); free=sorted(Mr.free_symbols,key=str)
sols=sp.solve(list(Mr*Mr-sp.eye(4)),free,dict=True)
fam=[sp.simplify(Mr.subs(s)) for s in sols]
desc=[]
for F_ in fam:
    fs=sorted(F_.free_symbols,key=str)
    if fs: desc.append("family")
    else: desc.append("+-AzT" if (F_==sp.Matrix((Az@T).astype(int)) or F_==-sp.Matrix((Az@T).astype(int))) else "other")
al,be=sp.symbols('al be'); gen=al*sp.Matrix(Ax.astype(int))+be*sp.Matrix(Ay.astype(int))
lin_ok=all(sp.simplify((Mr-gen).subs({free[i]:v for i,v in enumerate([sp.solve(sp.Eq(Mr[0,1],al),free[0])[0] if False else 0]*0)})) is not None for _ in [0])
span=sp.Matrix([list(Mr.diff(v)) for v in free]).rank()
AzT=Az@T
ok("2b. symmetric M anticommuting with T and A_z: %d free numbers (alpha, beta1, beta2); M^2 = 1 leaves %s; A_zT commutes with A_x, A_y: %s"
   %(len(free),sorted(set(desc)),np.allclose(AzT@Ax,Ax@AzT) and np.allclose(AzT@Ay,Ay@AzT)), len(free)==3 and "family" in desc and "other" not in desc and np.allclose(AzT@Ax,Ax@AzT))
# n even, n = 2 impossible
a_,b_,g_=sp.symbols('a_ b_ g_'); M2=sp.Matrix([[a_+g_,b_],[b_,a_-g_]]); s1=sp.solve(list(M2*sp.diag(1,-1)+sp.diag(1,-1)*M2),[a_,b_,g_],dict=True)[0]
ok("2c. two counters: symmetric and anticommuting with diag(1,-1) forces %s, so A_x = +-sigma_x and nothing is left for A_y"%s1, s1=={a_:0,g_:0})
# ---------------- section 3 ----------------
u=sp.symbols('u1:5',real=True); us=sp.Matrix(u); rho=(us.T*us)[0]
j=[(us.T*sp.Matrix(M.astype(int))*us)[0] for M in (Ax,Ay,Az)]
ok("3a. four real counters: j_x^2 + j_y^2 + j_z^2 = rho^2 identically; j_z, j_x, j_y as written in the note",
   sp.expand(sum(q**2 for q in j)-rho**2)==0 and sp.expand(j[2]-(u[0]**2-u[1]**2-u[2]**2+u[3]**2))==0 and sp.expand(j[0]-2*(u[0]*u[1]-u[2]*u[3]))==0 and sp.expand(j[1]-2*(u[0]*u[2]+u[1]*u[3]))==0)
u0=rng.normal(size=4); a=0.7; flow=lambda w: np.array([w@M@w for M in (Ax,Ay,Az)])
j0=flow(u0); w0=np.array([u0@M@T@u0 for M in (Ax,Ay,Az)]); e=0
for t in (0.3,1.1,2.9):
    ut=expm(a*T*t)@u0; e=max(e,np.abs(flow(ut)-(np.cos(2*a*t)*j0+np.sin(2*a*t)*w0)).max())
ok("3b. uniform column: j(t) = cos 2at j0 + sin 2at w0 (%.0e); |w0| = |j0|, w0.j0 = %.0e; T A_k T = A_k"%(e,w0@j0),
   e<1e-13 and abs(np.linalg.norm(w0)-np.linalg.norm(j0))<1e-13 and abs(w0@j0)<1e-13 and all(np.allclose(T@M@T,M) for M in (Ax,Ay,Az)))
# second set: all v with j_v = -j_u and w_v = -w_u
from scipy.optimize import least_squares
found=set(); nconv=0
for trial in range(300):
    uu=rng.normal(size=4) if trial%30==0 else uu
    ju=flow(uu); wu=np.array([uu@M@T@uu for M in (Ax,Ay,Az)])
    res=least_squares(lambda v: np.concatenate([flow(v)+ju,np.array([v@M@T@v for M in (Ax,Ay,Az)])+wu]),rng.normal(size=4)*2,xtol=1e-14,ftol=1e-14)
    if res.cost<1e-20:
        nconv+=1; v=res.x; found.add("+Tu" if np.allclose(v,T@uu,atol=1e-6) else ("-Tu" if np.allclose(v,-T@uu,atol=1e-6) else "other"))
ok("3c. second set with zero total flow at all times (j and w both reversed): %d of 300 searches converged, all on %s"%(nconv,sorted(found)), nconv>100 and found<={"+Tu","-Tu"} and len(found)==2)
# by hand, for the note's open point 2: (j, w) fix u up to its sign, so reversing both has exactly the two answers +-Tu
same=set(); nc=0
for trial in range(200):
    uu=rng.normal(size=4) if trial%20==0 else uu
    ju=flow(uu); wu=np.array([uu@M@T@uu for M in (Ax,Ay,Az)])
    res=least_squares(lambda v: np.concatenate([flow(v)-ju,np.array([v@M@T@v for M in (Ax,Ay,Az)])-wu]),rng.normal(size=4)*2,xtol=1e-14,ftol=1e-14)
    if res.cost<1e-20: nc+=1; same.add("+u" if np.allclose(res.x,uu,atol=1e-6) else ("-u" if np.allclose(res.x,-uu,atol=1e-6) else "other"))
n3=np.cross(j0,w0)/np.linalg.norm(j0); third=np.array([u0@(M@T)@u0 for M in (Ax,Ay,Az)])
frame=np.array([j0,w0,np.cross(j0,w0)/(u0@u0)])/(u0@u0)
ok("3c'. (j, w) of a column of four fix the column up to its sign: %d of 200 searches converged, all on %s; (j, w, j x w)/rho is a right-handed orthonormal frame (%.0e); "
   "so 'j and w both reversed' (a half turn of the frame about j x w) has exactly two answers"%(nc,sorted(same),np.abs(frame@frame.T-np.eye(3)).max()),
   nc>60 and same<={"+u","-u"} and np.abs(frame@frame.T-np.eye(3)).max()<1e-12 and np.linalg.det(frame)>0)
# 3.4 noise, 3.5 runner
blk=lambda M: np.block([[M,Z4],[Z4,M]]); A8=[blk(M) for M in (Ax,Ay,Az)]; T8=blk(T)
X=rng.normal(size=8); r=X@X; jj=np.array([X@M@X for M in A8]); Nn=np.eye(3)-np.outer(jj,jj)/r**2; ev=np.sort(np.linalg.eigvalsh(Nn))
sec=max(abs(X@(0.5*(A8[k]@A8[l]+A8[l]@A8[k]))@X/r-(k==l)) for k in range(3) for l in range(3))
ok("3d. noise N = delta - j j / rho^2 on eight: second moment = delta (%.0e); eigenvalues %s = (rho0^2/rho^2, 1, 1) with rho0^2/rho^2 = %.4f"
   %(sec,np.round(ev,4),(r*r-jj@jj)/r**2), sec<1e-14 and abs(ev[0]-(r*r-jj@jj)/r**2)<1e-13 and np.allclose(ev[1:],1))
eta=0.8; ee=rng.normal(size=3); ee/=np.linalg.norm(ee); Ae=sum(ee[k]*A8[k] for k in range(3)); Sm=expm(-eta*Ae/2)
urest=np.concatenate([u0,T@u0])/np.linalg.norm(u0)/np.sqrt(2); Xb=Sm@urest; rb=Xb@Xb; jb=np.array([Xb@M@Xb for M in A8]); Nb=np.eye(3)-np.outer(jb,jb)/rb**2
ok("3e. eight at rest run at rapidity eta: flow/count = %.6f along -e (tanh eta = %.6f); noise along e %.6f (1/cosh^2 = %.6f), across 1, 1"
   %(np.linalg.norm(jb)/rb,np.tanh(eta),ee@Nb@ee,1/np.cosh(eta)**2), abs(np.linalg.norm(jb)/rb-np.tanh(eta))<1e-12 and abs(ee@Nb@ee-1/np.cosh(eta)**2)<1e-12)
# L1: operator factorization on symbols: d_t + A_e d_x = e^{-eta A_e}(d_t' + A_e d_x'), and M = S M S for M anticommuting with A_e
w_,k_=0.37,-0.9   # symbols of d_t', d_x'
dt=np.cosh(eta)*w_-np.sinh(eta)*k_; dx=np.cosh(eta)*k_-np.sinh(eta)*w_      # d_t = cosh d_t' - sinh d_x', d_x = cosh d_x' - sinh d_t'
lhs=dt*np.eye(8)+dx*Ae; rhs=expm(-eta*Ae)@(w_*np.eye(8)+k_*Ae)
perp=np.cross(ee,[1,0,0]); perp/=np.linalg.norm(perp); Ap=sum(perp[k]*A8[k] for k in range(3))
ok("3f. L1: d_t + A_e d_x = e^{-eta A_e}(d_t' + A_e d_x') (%.0e); S M S = M for the cross direction and for T (%.0e, %.0e); S does not mix u with v"
   %(np.abs(lhs-rhs).max(),np.abs(Sm@Ap@Sm-Ap).max(),np.abs(Sm@T8@Sm-T8).max()), np.abs(lhs-rhs).max()<1e-13 and np.abs(Sm@Ap@Sm-Ap).max()<1e-13 and np.abs(Sm@T8@Sm-T8).max()<1e-13 and np.abs(Sm[:4,4:]).max()==0)
uu=u0/np.linalg.norm(u0); vv=T@uu; ju=flow(uu)
ru=(expm(-eta*sum(ee[k]*[Ax,Ay,Az][k] for k in range(3))/2)@uu); rv=(expm(-eta*sum(ee[k]*[Ax,Ay,Az][k] for k in range(3))/2)@vv)
ok("3g. L2-L3: rho_u' = cosh - sinh e.j_u (%.0e), rho_v' = cosh + sinh e.j_u (%.0e), sum = 2 cosh eta"
   %(abs(ru@ru-(np.cosh(eta)-np.sinh(eta)*ee@ju)),abs(rv@rv-(np.cosh(eta)+np.sinh(eta)*ee@ju))), abs(ru@ru-(np.cosh(eta)-np.sinh(eta)*ee@ju))<1e-13 and abs(ru@ru+rv@rv-2*np.cosh(eta))<1e-13)
th_,et_=sp.symbols('th et',real=True)
E1=sp.Rational(1,2)*(sp.sin(th_)**2*(sp.cosh(et_)**2+sp.sinh(et_)**2)+sp.cos(th_)**2)
ok("3h. 3.6: energy of the Klein-Gordon clock cos(a tau) for a runner = a^2/2 [cosh^2 - sinh^2 cos 2 theta]",
   sp.simplify(E1-sp.Rational(1,2)*(sp.cosh(et_)**2-sp.sinh(et_)**2*sp.cos(2*th_)))==0)
# ---------------- section 4 ----------------
e8=np.eye(8); U1=e8[0]; mV3=-e8[6]
turns={'yz':A8[1]@A8[2],'zx':A8[2]@A8[0],'xy':A8[0]@A8[1]}
name=lambda v: ("-" if v[np.argmax(np.abs(v))]<0 else "")+["u1","u2","u3","u4","v1","v2","v3","v4"][np.argmax(np.abs(v))]
got={k:(name(M@U1),name(M@mV3)) for k,M in turns.items()}
ok("4a. turns of the launched counters (u1, -v3): %s"%got, got=={'yz':('u3','v1'),'zx':('-u2','v4'),'xy':('-u4','-v2')})
rows=[(0,1),(4,1),(7,1),(3,-1),(6,-1),(2,1),(1,-1),(5,-1)]; R=np.zeros((8,8))
for r_,(j_,s_) in enumerate(rows): R[r_,j_]=s_
tA=[R@M@R.T for M in A8]; tT=R@T8@R.T
Gx=np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]],float); Gy=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,-1],[0,0,1,0]],float)
E=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0]],float)
m8=np.allclose(tA[2],np.block([[I4,Z4],[Z4,-I4]])) and np.allclose(tA[0],np.block([[Z4,Gx],[-Gx,Z4]])) and np.allclose(tA[1],np.block([[Z4,Gy],[-Gy,Z4]])) and np.allclose(tT,np.block([[Z4,E],[E,Z4]]))
# the eight lines as printed: coefficient table (target: [(coef of d_z self), (d_x source, sign), (d_y source, sign), (a source, sign)])
nm=['ft','fx','fy','fz','bt','bx','by','bz']; I=nm.index
lines={'ft':(-1,('by',+1),('bx',-1),('bx',+1)),'fx':(-1,('bz',+1),('bt',+1),('bt',-1)),'fy':(-1,('bt',-1),('bz',+1),('bz',+1)),'fz':(-1,('bx',-1),('by',-1),('by',-1)),
       'bt':(+1,('fy',-1),('fx',+1),('fx',+1)),'bx':(+1,('fz',-1),('ft',-1),('ft',-1)),'by':(+1,('ft',+1),('fz',-1),('fz',+1)),'bz':(+1,('fx',+1),('fy',+1),('fy',-1))}
Lz=np.zeros((8,8)); Lx=np.zeros((8,8)); Ly=np.zeros((8,8)); La=np.zeros((8,8))
for tname,(cz,(sxn,sxs),(syn,sys_),(san,sas)) in lines.items():
    i=I(tname); Lz[i,i]=cz; Lx[i,I(sxn)]=sxs; Ly[i,I(syn)]=sys_; La[i,I(san)]=sas
ok("4b. the map of the note gives A_z, A_x, A_y, T in blocks with G_x, G_y, E: %s; the eight printed lines = -A_z d_z - A_x d_x - A_y d_y + a T: %s"
   %(m8,np.allclose(Lz,-tA[2]) and np.allclose(Lx,-tA[0]) and np.allclose(Ly,-tA[1]) and np.allclose(La,tT)), m8 and np.allclose(Lz,-tA[2]) and np.allclose(Lx,-tA[0]) and np.allclose(Ly,-tA[1]) and np.allclose(La,tT))
# G's as turns on the orientation numbers (1, R_yz, R_zx, R_xy) <-> (t, x, y, z)
Ryz,Rzx,Rxy=Ay@Az,Az@Ax,Ax@Ay; basis=[I4,Ryz,Rzx,Rxy]
def coords(M): return np.array([np.trace(B.T@M)/4 for B in basis])
Lmat=lambda Rm: np.array([coords(Rm@B) for B in basis]).T; Rmat=lambda Rm: np.array([coords(B@Rm) for B in basis]).T
ok("4c. on (t,x,y,z): G_x = R_zx on the left: %s; G_y = -R_yz on the left: %s; E = -R_yz on the right: %s; all antisymmetric, square -1, G_x G_y = -G_y G_x, E commutes with both: %s"
   %(np.allclose(Gx,Lmat(Rzx)),np.allclose(Gy,-Lmat(Ryz)),np.allclose(E,-Rmat(Ryz)),
     all(np.allclose(M,-M.T) and np.allclose(M@M,-I4) for M in (Gx,Gy,E)) and np.allclose(Gx@Gy,-Gy@Gx) and np.allclose(E@Gx,Gx@E) and np.allclose(E@Gy,Gy@E)),
   np.allclose(Gx,Lmat(Rzx)) and np.allclose(Gy,-Lmat(Ryz)) and np.allclose(E,-Rmat(Ryz)) and np.allclose(Gx@Gy,-Gy@Gx) and np.allclose(E@Gx,Gx@E))
# for the draft of 21 Nov: J and the exchange of partners in the order (f|b); which set holds which counters
Jf=R@np.block([[Z4,-I4],[I4,Z4]])@R.T
sets_u=sorted(nm[i] for i in range(8) if abs(R[i,:4]).sum()>0); sets_v=sorted(nm[i] for i in range(8) if abs(R[i,4:]).sum()>0)
ok("4d. in the order (f|b): J = diag(-E,-E): %s; J T = [[0,1],[1,0]] (each f_k onto its own b_k): %s; first set holds %s, second set %s"
   %(np.allclose(Jf,np.block([[-E,Z4],[Z4,-E]])),np.allclose(Jf@tT,np.block([[Z4,I4],[I4,Z4]])),sets_u,sets_v),
   np.allclose(Jf,np.block([[-E,Z4],[Z4,-E]])) and np.allclose(Jf@tT,np.block([[Z4,I4],[I4,Z4]])) and sets_u==['bx','by','ft','fz'] and sets_v==['bt','bz','fx','fy'])
# ---------------- section 5 ----------------
Nn8=tT-tA[2]
ok("5a. N = T - A_z in (f|b) = [[-1,E],[E,1]], N^2 = 0", np.allclose(Nn8,np.block([[-I4,E],[E,I4]])) and np.allclose(Nn8@Nn8,0))
pairs={'x':[('ft','by',-1),('fx','bz',-1),('fy','bt',+1),('fz','bx',+1)],'y':[('ft','bx',+1),('fx','bt',-1),('fy','bz',-1),('fz','by',+1)],'coin':[('ft','bx',+1),('fx','bt',-1),('fy','bz',+1),('fz','by',-1)]}
def piece_matrix(pl):
    M=np.zeros((8,8))
    for F,B,s in pl: M[I(F),I(B)]=s; M[I(B),I(F)]=s
    return M
coinM=np.zeros((8,8))
for F,B,s in pairs['coin']: coinM[I(F),I(B)]=s; coinM[I(B),I(F)]=-s
ok("5b. pieces: F <- 1/2[F+sB](x-) + 1/2[F-sB](x+), B <- s/2[F+sB](x-) - s/2[F-sB](x+) is (1 + A)/2 from x-, (1 - A)/2 from x+ with the note's pairs: x %s, y %s; coin pairs give T: %s"
   %(np.allclose(piece_matrix(pairs['x']),tA[0]),np.allclose(piece_matrix(pairs['y']),tA[1]),np.allclose(coinM,tT)), np.allclose(piece_matrix(pairs['x']),tA[0]) and np.allclose(piece_matrix(pairs['y']),tA[1]) and np.allclose(coinM,tT))
# 5.3 composed tick: W brackets as printed
W={'ft':[('ft',''),('by','x+'),('bx','y-'),('fz','xy+')],'bt':[('bt',''),('fy','x-'),('fx','y+'),('bz','xy+')],
   'fx':[('fx',''),('bz','x+'),('bt','y+'),('fy','xy-')],'bx':[('bx',''),('fz','x-'),('ft','y-'),('by','xy-')],
   'fy':[('fy',''),('bt','x-'),('bz','y+'),('fx','xy+')],'by':[('by',''),('ft','x+'),('fz','y-'),('bx','xy+')],
   'fz':[('fz',''),('bx','x-'),('by','y-'),('ft','xy-')],'bz':[('bz',''),('fx','x+'),('fy','y+'),('bt','xy-')]}
def Wmat(sxv,syv):
    M=np.zeros((8,8))
    for tname,terms in W.items():
        for src,tag in terms:
            sg=1 if (tag=='' or tag.endswith('+')) else -1
            fac={'':1,'x':sxv,'y':syv,'xy':sxv*syv}[tag.rstrip('+-')]
            M[I(tname),I(src)]+=sg*fac
    return M
okW=all(np.allclose(Wmat(a_,b_),np.eye(8)-a_*tA[0]-b_*tA[1]+a_*b_*tA[1]@tA[0]) for a_ in (1,-1) for b_ in (1,-1))
# flip partner and sign in the composed lines: f_t: +W_bx, f_x: -W_bt, f_y: +W_bz, f_z: -W_by, b_t: +W_fx, b_x: -W_ft, b_y: +W_fz, b_z: -W_fy
part={'ft':('bx',1),'fx':('bt',-1),'fy':('bz',1),'fz':('by',-1),'bt':('fx',1),'bx':('ft',-1),'by':('fz',1),'bz':('fy',-1)}
eps=np.array([1,1,1,1,-1,-1,-1,-1]); err=0
for _ in range(6):
    k=rng.normal(size=3)*2; h=rng.uniform(0.05,0.5); at=rng.uniform(0,0.4)
    sh=lambda Am,kk: 0.5*(np.eye(8)+Am)*np.exp(-1j*kk*h)+0.5*(np.eye(8)-Am)*np.exp(1j*kk*h)
    prod=(np.eye(8)+at*Nn8)@sh(tA[2],k[2])@sh(tA[1],k[1])@sh(tA[0],k[0])
    comp=np.zeros((8,8),complex)
    for a_ in (1,-1):
        for b_ in (1,-1):
            Wm=0.25*Wmat(a_,b_)*np.exp(1j*(k[0]*a_+k[1]*b_)*h)
            for tname in nm:
                i=I(tname); zs=np.exp(-1j*k[2]*eps[i]*h); pn,ps=part[tname]; ip=I(pn); zp=np.exp(-1j*k[2]*eps[ip]*h)
                comp[i]+=(1-at*eps[i])*zs*Wm[i]+ps*at*zp*Wm[ip]
    err=max(err,np.abs(comp-prod).max())
yx=all(np.allclose((np.eye(8)-b_*tA[1])@(np.eye(8)-a_*tA[0])-(np.eye(8)-a_*tA[0])@(np.eye(8)-b_*tA[1]),2*a_*b_*tA[1]@tA[0]) for a_ in (1,-1) for b_ in (1,-1))
ok("5c. the eight printed brackets W = 1 - sx A_x - sy A_y + sx sy A_y A_x: %s; the eight composed lines = (1 + ah N) S_z S_y S_x on 6 random modes: %.0e; "
   "stepping y before x reverses every sx sy term: %s"%(okW,err,yx), okW and err<1e-13 and yx)
# 5.4-5.5: first-order step equations (as the lines, checked 18 Nov) growth and difference
def additive(k,h,at,loss=True):
    E_=np.diag(np.exp(-1j*k[2]*eps*h))
    base=(np.eye(8)+at*Nn8) if loss else (np.cos(at)*np.eye(8)+np.sin(at)*tT)
    return base@E_-1j*np.sin(k[0]*h)*tA[0]-1j*np.sin(k[1]*h)*tA[1]
def product(k,h,at,loss=True):
    sh=lambda Am,kk: 0.5*(np.eye(8)+Am)*np.exp(-1j*kk*h)+0.5*(np.eye(8)-Am)*np.exp(1j*kk*h)
    base=(np.eye(8)+at*Nn8) if loss else (np.cos(at)*np.eye(8)+np.sin(at)*tT)
    return base@sh(tA[2],k[2],)@sh(tA[1],k[1])@sh(tA[0],k[0])
gro={}
for at in (0.0,0.1,0.2,0.3):
    g=0
    for kx in np.linspace(-np.pi,np.pi,41):
        for ky in np.linspace(-np.pi,np.pi,41):
            for kz in (0,0.7,np.pi/2):
                g=max(g,np.abs(np.linalg.eigvals(additive(np.array([kx,ky,kz]),1.0,at,loss=False))).max())
    gro[at]=round(g,3)
kk=np.array([0.7,-0.5,0.4]); dif=[np.abs(additive(kk,h,1.0*h)-product(kk,h,1.0*h)).max() for h in (0.1,0.05,0.025)]
cnt=max(np.abs(np.abs(np.linalg.eigvals(product(rng.normal(size=3)*3,1.0,0.2,loss=False)))-1).max() for _ in range(5))
ok("5d. composed tick, loss out, keeps the count (|eigenvalue| - 1 = %.0e); step equations, loss out: largest growth per tick at ah = 0, 0.1, 0.2, 0.3: %s "
   "(note: 'up to 1.76'); the two forms differ by %.1e, %.1e, %.1e at h = 0.1, 0.05, 0.025 on my mode (ratios %.2f, %.2f: second order)"
   %(cnt,gro,*dif,dif[0]/dif[1],dif[1]/dif[2]), cnt<1e-12 and abs(dif[0]/dif[1]-4)<0.4)
# 5.6: pairs along z vs 1+1 ; 5.7: own clock coin positive after two sign changes
sub=lambda F,B: np.array([[Nn8[I(F),I(F)],Nn8[I(F),I(B)]],[Nn8[I(B),I(F)],Nn8[I(B),I(B)]]])
r56={p_:("same" if np.allclose(sub(*p_),[[-1,1],[-1,1]]) else ("other sign" if np.allclose(sub(*p_),[[-1,-1],[1,1]]) else "?")) for p_ in (('ft','bx'),('fy','bz'),('fx','bt'),('fz','by'))}
D=np.diag([1,1,1,1,-1,1,-1,1.])     # b_t and b_y counted with the other sign
# clock z, loss in: d_z f = ... - a f + a E b ; d_z b = ... - a b - a E f  -> point matrix [[-1, E],[-E, -1]]
Pz=np.block([[-I4,E],[-E,-I4]]); Pz2=D@Pz@D; offd=Pz2+np.eye(8)
ok("5e. 5.6: flip pairs against the 1+1 point matrix: %s; 5.7: in the clock z the point part is -1 + exchange with every entry >= 0 after b_t, b_y change sign: %s (columns add to 0: %s)"
   %(r56,(offd>=0).all() and np.allclose(offd,offd.T) and np.allclose(offd.sum(0),1),np.allclose(Pz2.sum(0),0)),
   list(r56.values())==["same","same","other sign","other sign"] and (offd>=0).all() and np.allclose(Pz2.sum(0),0))
Kx=np.block([[Z4,-Gx],[-Gx,Z4]])
ok("5f. 5.7: the sideways matrix of the clock z, [[0,-G_x],[-G_x,0]], has square -1: %s (so its exponential is cos + K sin: a shift by an imaginary distance)"%np.allclose(Kx@Kx,-np.eye(8)), np.allclose(Kx@Kx,-np.eye(8)))
print("\nALL PASS" if not fails else "\nFAILED %d: %s"%(len(fails),[f[:40] for f in fails]))
