"""The eight detectors from 'a walker at rest, seen by detectors that run' (argument of 17 Nov 2026).
Units c = 1.  u = four counters, v = four added, real matrices of IV.4b.
 1. two real counters hold the flip and two directions of run, not three; the 4x4 real set holds three
 2. in the four, the time flip and the half-turn in (y,z) hit the same counters: T R_yz = diag(1,-1,1,-1)
 3. with four counters the flow is light-like for EVERY u: rho^2 = |j|^2 (no walker at rest, proper count 0)
 4. with eight and v = T u: zero flow, and each orientation holds the same amount forward and backward
 5. the rest walker seen from a run: S = exp(eta A_n/2) carries the rest lines into the 3+1 lines
 6. (rho, j) of the eight = rho0 (cosh eta, n sinh eta): every frame agrees on rho0; each set alone beats, the sum is steady
 7. complex form: psi = u + i v obeys i d/dt psi = (A.p + (iT) a) psi, (iT)^2 = 1, H^2 = p^2 + a^2
"""
import numpy as np, sympy as sp, itertools
from scipy.linalg import expm
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m); 
    if not c: fails.append(m)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float)
Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float)
A=[Ax,Ay,Az]; I4=np.eye(4); ac=lambda P,Q: P@Q+Q@P
# 1
good=all(np.allclose(M@M,I4) and np.allclose(M,M.T) for M in A) and np.allclose(T@T,-I4) and np.allclose(T,-T.T) \
     and all(np.allclose(ac(P,Q),0) for P,Q in itertools.combinations(A+[T],2))
a,b,c_,d=sp.symbols('a b c d'); F=sp.Matrix([[a,b],[c_,d]]); e=sp.Matrix([[0,1],[-1,0]]); sz=sp.diag(1,-1); sx=sp.Matrix([[0,1],[1,0]])
sol=sp.solve(list(F*e+e*F)+list(F*sz+sz*F)+list(F*sx+sx*F),[a,b,c_,d],dict=True)
ok("1. 4x4 real: A_x,A_y,A_z symmetric, square +1; T antisymmetric, square -1; all six pairs anticommute. "
   "2x2 real: flip e, runs s_z and s_x exist; a third run anticommuting with all three: only %s"%sol, good and sol==[{a:0,b:0,c_:0,d:0}])
# 2
Ryz=Ay@Az; G=T@Ryz
ok("2. T R_yz = diag%s ; T e1 = %s, R_yz e1 = %s: the flip and the half-turn in (y,z) land in the same counter"
   %(tuple(np.diag(G).astype(int)),T[:,0].astype(int),Ryz[:,0].astype(int)), np.allclose(G,np.diag([1,-1,1,-1])))
# 3
u=sp.Matrix(sp.symbols('u1:5')); rho=(u.T*u)[0]; j=[(u.T*sp.Matrix(M)*u)[0] for M in A]
ident=sp.expand(rho**2-sum(x**2 for x in j))
ok("3. four counters: rho^2 - (j_x^2+j_y^2+j_z^2) = %s for every u (symbolic); j_z = %s"%(ident,sp.factor(j[2])), ident==0)
# 4
rng=np.random.default_rng(3); u0=rng.normal(size=4); v0=T@u0
jr=[u0@M@u0+v0@M@v0 for M in A]
pairs=[(u0[0],-v0[2]),(v0[0],u0[2]),(v0[3],-u0[1]),(-u0[3],-v0[1])]   # (forward, backward) per orientation, IV.5a table
ok("4. eight, v = T u: flow = %s; forward and backward amounts per orientation equal: %s"
   %(np.round(jr,15),[bool(np.isclose(p,q)) for p,q in pairs]), np.allclose(jr,0) and all(np.isclose(p,q) for p,q in pairs))
# 5
n=rng.normal(size=3); n/=np.linalg.norm(n); An=sum(n[k]*A[k] for k in range(3)); eta=0.83; am=0.7
S=expm(eta*An/2); g,be=np.cosh(eta),np.tanh(eta)
c5a=np.allclose(g*(I4-be*An)@S@T, T@S)            # <=> u(t,x)=S exp(aT tau)u0, tau=g(t-be n.x), solves d_t u = -A.grad u + aTu
def U(t,x,w): return S@expm(am*T*g*(t-be*(n@x)))@w
t0,x0,h=0.37,rng.normal(size=3),1e-5
dt=(U(t0+h,x0,u0)-U(t0-h,x0,u0))/(2*h)
gr=[(U(t0,x0+h*np.eye(3)[k],u0)-U(t0,x0-h*np.eye(3)[k],u0))/(2*h) for k in range(3)]
res=dt+sum(A[k]@gr[k] for k in range(3))-am*T@U(t0,x0,u0)
ok("5. S = exp(eta A_n/2), random direction n: gamma(1 - beta A_n) S T = T S, and u = S exp(aT tau) u0 solves the 3+1 lines "
   "(residual %.1e)"%np.abs(res).max(), c5a and np.abs(res).max()<1e-8)
# 6
ts=np.linspace(0,9,400); ru,rv,rj=[],[],[]
for t in ts:
    uu,vv=U(t,0*x0,u0),U(t,0*x0,v0); ru.append(uu@uu); rv.append(vv@vv); rj.append([uu@M@uu+vv@M@vv for M in A])
ru,rv,rj=np.array(ru),np.array(rv),np.array(rj); r0=2*u0@u0
ok("6. eight seen from the run: rho = %.6f = rho0 cosh eta, j = rho0 sinh eta n (err %.1e), rho^2-|j|^2 = rho0^2 (err %.1e); "
   "one set alone swings between %.3f and %.3f, the two together stay at %.6f"
   %(ru[0]+rv[0],np.abs(rj-r0*np.sinh(eta)*n).max(),abs((ru+rv)[5]**2-(rj[5]**2).sum()-r0**2),ru.min(),ru.max(),(ru+rv).mean()),
   np.allclose(ru+rv,r0*np.cosh(eta)) and np.allclose(rj,r0*np.sinh(eta)*n) and ru.max()-ru.min()>0.1)
# 7
p=rng.normal(size=3); H=sum(p[k]*A[k] for k in range(3))+am*(1j*T)
ok("7. beta = iT is hermitian with square 1; H = A.p + a(iT): H^2 = (p^2+a^2) 1",
   np.allclose((1j*T)@(1j*T),I4) and np.allclose(1j*T,(1j*T).conj().T) and np.allclose(H@H,(p@p+am**2)*I4))

# ---- emergence of the counters from runners (question of the same day) ----
# 8. space counters are the time counters sorted again: streams of A_x, A_y are sums/differences of one forward and one backward counter
eps=np.diag(Az)                                      # time sense of each counter: +1 forward, -1 backward (clock z)
def pairs_of(M): return sorted({tuple(sorted((i,int(np.flatnonzero(M[:,i])[0])))) for i in range(4)})
px,py,pT=pairs_of(Ax),pairs_of(Ay),pairs_of(T)
mixed=all(eps[i]*eps[j]==-1 for i,j in px+py+pT)
ok("8. time senses (%s). A run along x pairs counters %s, along y pairs %s, the flip pairs %s (numbered from 0): every pair is one forward "
   "with one backward; x and y pair them differently, which two counters cannot do"%(eps.astype(int),px,py,pT), mixed and px!=py)
# 9. the added four are the original four a quarter period on; a runner reads both at one instant, a quarter wavelength apart
q=np.pi/(2*am)
c9a=np.allclose(expm(am*T*(t0+q))@u0, expm(am*T*t0)@(T@u0))
lam4=np.pi/(2*am*g*be)                               # quarter wavelength in the runner's frame
c9b=np.allclose(U(t0,x0-lam4*n,u0), U(t0,x0,T@u0))
ok("9. at rest v(t) = u(t + quarter period) (v0 = T u0); for the runner the same v is u at the same instant, a quarter wavelength "
   "%.4f back along the run (wavelength = 2 pi/(a sinh eta) = %.4f)"%(lam4,4*lam4), c9a and c9b)
# 10. four counters: steady count at rest, but the runner sees it swing in space; eight: steady for both
rest_u=[(expm(am*T*t)@u0)@(expm(am*T*t)@u0) for t in ts]; rest_j=[np.linalg.norm([(expm(am*T*t)@u0)@M@(expm(am*T*t)@u0) for M in A]) for t in ts]
xs=np.linspace(0,4*lam4,200); sp_u=np.array([U(t0,xx*n,u0)@U(t0,xx*n,u0) for xx in xs]); sp_v=np.array([U(t0,xx*n,v0)@U(t0,xx*n,v0) for xx in xs])
ok("10. four at rest: count steady (%.4f), flow speed always %.4f of the count (going round at c). Runner, one instant, along one "
   "wavelength: four swing between %.3f and %.3f; eight stay at %.4f"%(rest_u[0],rest_j[7]/rest_u[7],sp_u.min(),sp_u.max(),(sp_u+sp_v).mean()),
   np.ptp(rest_u)<1e-9 and np.allclose(np.array(rest_j),rest_u[0]) and np.ptp(sp_u)>0.1 and np.ptp(sp_u+sp_v)<1e-9)

# 11. the eight operations the runs generate (IV.5b (B)) on the FOUR counters land in pairs on the reference counter: one pure turn and one run each
ops={'1':I4,'run x':Ax,'run y':Ay,'run z':Az,'R_yz':Ay@Az,'R_zx':Az@Ax,'R_xy':Ax@Ay,'all three runs':Ax@Ay@Az}
land={k:int(np.flatnonzero((M@I4[:,0]).round())[0]) for k,M in ops.items()}
groups={}
for k,c in land.items(): groups.setdefault(c,[]).append(k)
pairs_ok=all(len(g)==2 and sum(('run' in x) for x in g)==1 for g in groups.values())
rank8=np.linalg.matrix_rank(np.array([M.flatten() for M in ops.values()]))
ok("11. on four counters the 8 run products send counter 1 to: %s -- four pairs, each one pure turn with one run; "
   "as frames (eight detectors, IV.5b (D)) the 8 are independent, rank %d"%({c+1:g for c,g in sorted(groups.items())},rank8), pairs_ok and rank8==8)

# ---- the time flip that keeps the orientation (argument of 17 Nov, after rereading IV.4c-IV.5b) ----
# 11. on the four counters: matrices that reverse every run (anticommute with A_x, A_y, A_z) and commute with the flip T
import sympy as sp
Xs=sp.Matrix(4,4,sp.symbols('x0:16')); eqs=[]
for M in A: eqs+=list(Xs*sp.Matrix(M)+sp.Matrix(M)*Xs)
eqs+=list(Xs*sp.Matrix(T)-sp.Matrix(T)*Xs)
sol=sp.solve(eqs,list(Xs),dict=True)[0]; Xgen=Xs.subs(sol)
free=sorted(Xgen.free_symbols,key=str); Tlike=all(sp.simplify(Xgen-free[0]*sp.Matrix(T)*(Xgen[0,2]/free[0]))==sp.zeros(4) for _ in [0]) if len(free)==1 else False
ok("11. four counters: what reverses every run and commutes with the flip is %d-parameter, = multiple of T: %s; its square is -lambda^2 (never +1): "
   "no exchange of forward and backward that keeps the orientation"%(len(free),Tlike), len(free)==1 and Tlike)
# 12. on the eight: J T8 reverses every run, keeps every rotation, commutes with the flip, squares to +1, and fixes the orientation of each detector
Z4=np.zeros((4,4)); J8=np.block([[Z4,-I4],[I4,Z4]]); T8=np.block([[T,Z4],[Z4,T]]); A8=[np.block([[M,Z4],[Z4,M]]) for M in A]
X8=J8@T8
c12=all(np.allclose(X8@M,-M@X8) for M in A8) and all(np.allclose(X8@(P@Q),(P@Q)@X8) for P,Q in itertools.combinations(A8,2)) \
    and np.allclose(X8@T8,T8@X8) and np.allclose(X8@X8,np.eye(8))
# IV.5a table: (forward, backward) detector of each orientation, as signed unit vectors in (u1..u4, v1..v4)
e=np.eye(8); orient={'as launched':(e[0],-e[6]),'(y,z)':(e[4],e[2]),'(z,x)':(e[7],-e[1]),'(x,y)':(-e[3],-e[5])}
c12b=all(np.allclose(X8@f,b) for f,b in orient.values())
ok("12. eight: X = J T reverses every run, keeps every rotation, commutes with the flip, X^2 = 1, and sends the forward detector of each "
   "orientation onto the backward detector of the SAME orientation (IV.5a table): %s"%c12b, c12 and c12b)
# 13. on the four, the flip T moves the orientation: T e1 lands on the slot of 'turned in (y,z)', where the run along y also lands
ok("13. four counters: T e1 = %s, R_yz e1 = %s, A_y e1 = %s: the flip, the half-turn in (y,z) and the run along y all land on counter 3"
   %(T[:,0].astype(int),(Ay@Az)[:,0].astype(int),Ay[:,0].astype(int)), np.allclose(np.abs(T[:,0]),np.abs((Ay@Az)[:,0])) and np.allclose(np.abs(T[:,0]),np.abs(Ay[:,0])))
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
