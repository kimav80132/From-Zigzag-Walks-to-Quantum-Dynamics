"""Checks for the draft's block "Proposed for VI.5 (D): read the other way, a count that settles gives exclusion, with no walls" (23 Nov 2026).
hbar = c = 1.  Master's symbols: coin = cos(theta) + sin(theta) T; M_k = [[-k, a],[a, k]], L_k(tau) = e^(tau M_k), w_k = sqrt(a^2 + k^2).
 1. remark 2: a closed path of the walk (same site, same sense) has 2m flips and the sign (-1)^m; no walls
 2. (1), (2): with the flip T the rates are +-sqrt(a^2 + k^2); with the swap in its place, +-sqrt(a^2 - k^2)
 3. remark 1: a real turn that keeps the sum of squares has its turn angles in pairs +w, -w
 4. (3): L_k has the values e^(-w tau), e^(+w tau); tr L_k = 2 cosh(w tau)
 5. (4) and the table: of the four ways only det(1 + L) is a count
 6. remark 8: one slot below 1 with no growing partner: both ways are counts
 7. (5): the two-walker term of det(1 + L) is the trace on the columns odd under exchange
"""
import numpy as np, itertools, sympy as sp
from scipy.linalg import expm
rng=np.random.default_rng(11); fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
T2=np.array([[0,1],[-1,0]],float); S2=np.array([[0,1],[1,0]],float); Az=np.diag([1.,-1])
# 1. enumerate the closed paths of N ticks: at each tick the walker keeps (cos) or flips (sin, with the entry of T)
th=0.4; c,s=np.cos(th),np.sin(th); N=10; n=N+2; dim=2*n
H=np.zeros((dim,dim))
for x in range(n):
    H[2*((x+1)%n),2*x]=1; H[2*((x-1)%n)+1,2*x+1]=1
U=np.linalg.matrix_power(np.kron(np.eye(n),c*np.eye(2)+s*T2)@H,N)
tot=0.0; bad=0; count=0; by_m={}
for flips in itertools.product((0,1),repeat=N):
    x=0; e=0; w=1.0                                           # e = 0 forward (moves +1), 1 backward (moves -1)
    for f in flips:
        x+= 1 if e==0 else -1
        if f: w*= s*T2[1-e,e]; e=1-e
        else: w*= c
    if x==0 and e==0:
        m2=sum(flips); count+=1; tot+=w; by_m[m2]=by_m.get(m2,0)+1
        if m2%2 or np.sign(w)!=(-1)**(m2//2): bad+=1
ok("1. %d ticks: %d closed paths (same site, same sense), flips %s; every one has sign (-1)^(flips/2) (%d exceptions); their sum %.10f = U^N[A,A] = %.10f"
   %(N,count,dict(sorted(by_m.items())),bad,tot,U[0,0]), bad==0 and abs(tot-U[0,0])<1e-12 and count>10)
# 2
a=0.7; ks=np.array([0.3,0.7,1.5]); wT=[np.sort(np.abs(np.linalg.eigvals(-1j*k*Az+a*T2).imag))[-1] for k in ks]; eS=[np.linalg.eigvals(-1j*k*Az+a*S2) for k in ks]
ok("2. a = 0.7, k = %s: with the flip T the rates are +-%s = +-sqrt(a^2 + k^2); with the swap the values are %s: +-sqrt(a^2 - k^2), growth and decay below k = a"
   %(ks,np.round(wT,4),[np.round(np.sort_complex(e),4).tolist() for e in eS]), np.allclose(wT,np.hypot(a,ks)) and np.allclose(sorted(eS[0].real),[-np.sqrt(a*a-0.09),np.sqrt(a*a-0.09)]))
# 3
G=rng.normal(size=(8,8)); G=G-G.T; Q=expm(0.4*G); ang=np.sort(np.angle(np.linalg.eigvals(Q)))                   # a turn built up from a rate matrix G = -G^T
ok("3. a real 8 x 8 turn that keeps the sum of squares (Q^T Q = 1, largest miss %.0e): turn angles %s: in pairs +w, -w"%(np.max(np.abs(Q.T@Q-np.eye(8))),np.round(ang,3)), np.allclose(ang,-ang[::-1]) and np.allclose(Q.T@Q,np.eye(8)))
# 4
k=0.9; tau=1.3; w=np.hypot(a,k); L=expm(tau*np.array([[-k,a],[a,k]])); ev=np.sort(np.linalg.eigvals(L).real)
ok("4. a = 0.7, k = 0.9, tau = 1.3: L_k = e^(tau M_k) has the values %s = e^(-w tau), e^(+w tau) = %.5f, %.5f; tr L = %.5f = 2 cosh(w tau)"
   %(np.round(ev,5),np.exp(-w*tau),np.exp(w*tau),np.trace(L)), np.allclose(ev,[np.exp(-w*tau),np.exp(w*tau)]) and abs(np.trace(L)-2*np.cosh(w*tau))<1e-12)
# 5
g,d=ev[1],ev[0]; z=sp.symbols('z'); rows=[]
for name,expr in (("at most one per slot, det(1 + L)",(1+z*g)*(1+z*d)),("any number, 1/det(1 - L)",1/((1-z*g)*(1-z*d))),
                  ("1/det(1 + L)",1/((1+z*g)*(1+z*d))),("det(1 - L)",(1-z*g)*(1-z*d))):
    co=[float(sp.series(expr,z,0,7).removeO().coeff(z,i)) for i in range(7)]; pos=all(x>=0 for x in co); fin=abs(co[6])<1e-9 or abs(co[6])<abs(co[5])
    rows.append((name,co,pos,fin))
ok("5. weights of N = 0..6 walkers: "+"; ".join("%s: %s%s"%(nm,np.round(co,2).tolist(),"" if (p and f) else (" NEGATIVE WEIGHTS" if not p else " NO FINITE SUM (x %.2f each time)"%g)) for nm,co,p,f in rows),
   [(p and f) for _,_,p,f in rows]==[True,False,False,False])
# 6
rows=[]
for name,expr in (("at most one",1+z*d),("any number",1/(1-z*d))):
    co=[float(sp.series(expr,z,0,7).removeO().coeff(z,i)) for i in range(7)]; rows.append((name,co,all(x>=0 for x in co),sum(co)))
ok("6. one slot with weight %.4f and no growing partner: "%d+"; ".join("%s: %s"%(nm,np.round(co,4).tolist()) for nm,co,_,_ in rows)+": both are counts", all(p for _,_,p,_ in rows))
# 7
Lr=expm(0.3*rng.normal(size=(5,5))); Lr=Lr@Lr.T
minors=sum(np.linalg.det(Lr[np.ix_(S,S)]) for S in itertools.combinations(range(5),2)); two=0.5*(np.trace(Lr)**2-np.trace(Lr@Lr))
Pm=np.zeros((25,25))
for i in range(5):
    for j in range(5):
        Pm[5*i+j,5*i+j]+=0.5; Pm[5*j+i,5*i+j]-=0.5                    # projector on the columns odd under exchange
odd=np.trace(Pm@np.kron(Lr,Lr))
ok("7. two-walker term of det(1 + L), 5 slots: sum of 2 x 2 minors %.6f = [(tr L)^2 - tr L^2]/2 = %.6f = trace of L x L on the columns odd under exchange = %.6f"%(minors,two,odd),
   abs(minors-two)<1e-9 and abs(odd-two)<1e-9)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
