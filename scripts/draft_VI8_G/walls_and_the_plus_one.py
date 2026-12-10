"""Checks for the draft's block "Proposed for VI.8, a new part (G): between two walls, the +1 of exclusion is the two flips" (23 Nov 2026).
hbar = c = 1.  In the block: gap d, tilt k, w_k = sqrt(a^2 + k^2), M_k = [[-k, a],[a, k]] (III.15d), u_k = (w_k - a)/(w_k + a) e^(-2 w_k d),
W_j the rates of the patterns that fit.  In this script the same things are called L, s, kappa, M, u, w_j (the letters of the note, sections 13-15).
 A1   (1): the table of the gap with the flip certain on the two wall sites: det(1 - uU) = 1 + u^(2N), no flips in the gap; one wall with coin -T: 1 - u^(2N)
 A1b  the same determinant with flips in the gap is the chain across (note 14)
 A2   (2)-(4): a wall as a stretch of large positive flip rate leaves the column (1,1) on both sides; g = e^(w d)(w + a)/w [1 + u];
      the rate's sign reversed in one wall: 1 - e^(-2 w d)
 B1   (5): prod_j (1 + k^2/W_j^2) = g(k)/g(0), 200000 patterns, a d = 1.3
 B2   (8): the gap part of the sum of the rates, (1/pi) int ln(1 + u) dk; times -1 it is -0.01905422, -0.00243490, -0.00048035 at a d = 0.5, 1.3, 2 and -pi/24d at a = 0
 C1   (10): share of the count in which a slot is filled, 1/(e^(2kd) + 1) at a = 0: VI.8 (2) with clock length 2d
 C2   the table of (C): weights of N walkers per pair of tilts in the four pairings
 C3   the same four at a = 0: -pi/24d, +pi/48d, -pi/24d, +pi/12d
"""
import numpy as np, sympy as sp
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.integrate import quad
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
T2=np.array([[0,1],[-1,0]],float)
def table(L,th,right_coin):
    ns=L+1; dim=2*ns; H=np.zeros((dim,dim))
    for x in range(ns):
        if x+1<ns: H[2*(x+1),2*x]=1
        if x-1>=0: H[2*(x-1)+1,2*x+1]=1
    C=np.kron(np.eye(ns),np.cos(th)*np.eye(2)+np.sin(th)*T2); C[0:2,0:2]=T2; C[2*L:2*L+2,2*L:2*L+2]=right_coin
    keep=[0]+[i for x in range(1,L) for i in (2*x,2*x+1)]+[2*L+1]; return (C@H)[np.ix_(keep,keep)]
L=6; us=np.array([0.3,0.7,0.95,1.2]); U=table(L,0.0,T2); U2=table(L,0.0,-T2)
d1=np.array([np.linalg.det(np.eye(2*L)-u*U) for u in us]); d2=np.array([np.linalg.det(np.eye(2*L)-u*U2) for u in us])
ok("A1. gap of %d, no flips, u = %s: det(1 - uU) = %s = 1 + u^(2L); one wall with coin -T: %s = 1 - u^(2L)"%(L,us,np.round(d1,5),np.round(d2,5)),
   np.allclose(d1,1+us**(2*L)) and np.allclose(d2,1-us**(2*L)))
th=0.21; Uf=table(L,th,T2); S_=np.sin(th); worst=0
for u in us:
    chain=np.array([u,1.])@np.linalg.matrix_power(np.array([[u*u,S_*u],[S_*u,1.]]),L-1)@np.array([u,1.]); worst=max(worst,abs(np.linalg.det(np.eye(2*L)-u*Uf)-chain))
ok("A1b. with flips in the gap (coin angle 0.21): det(1 - uU) = (u,1) [[u^2, Su],[Su, 1]]^(L-1) (u,1)^T, the note's line (largest difference %.0e)"%worst, worst<1e-12)
s=0.8; a=0.6; Lc=1.7; kap=np.hypot(s,a); M=np.array([[-s,a],[a,s]]); rho=(kap-a)/(kap+a); uu=rho*np.exp(-2*kap*Lc)
g=np.ones(2)@expm(Lc*M)@np.ones(2); gm=np.array([1.,-1.])@expm(Lc*M)@np.ones(2)
Abig=1e7; w,v=np.linalg.eigh(np.array([[-s,Abig],[Abig,s]])); grow=v[:,np.argmax(w)]/v[0,np.argmax(w)]; dec=v[:,np.argmin(w)]/v[0,np.argmin(w)]
w2,v2=np.linalg.eigh(np.array([[-s,-Abig],[-Abig,s]])); dec2=v2[:,np.argmin(w2)]/v2[0,np.argmin(w2)]
ok("A2. wall = region of large positive flip rate: column that grows into the gap from the left wall = (%.4f, %.4f); column that dies in the right wall = (%.4f, %.4f), "
   "at right angles to the row (1,1).  g = %.6f = e^(kL)(k+a)/k [1 + u] = %.6f.  Rate's sign reversed in one wall: it dies along (%.4f, %.4f), and (1,-1) e^(LM) (1,1)^T = %.6f = -(2s/k) sinh kL = %.6f"
   %(grow[0],grow[1],dec[0],dec[1],g,np.exp(kap*Lc)*(kap+a)/kap*(1+uu),dec2[0],dec2[1],gm,-(2*s/kap)*np.sinh(kap*Lc)),
   np.allclose(grow,[1,1],atol=1e-6) and np.allclose(dec,[1,-1],atol=1e-6) and np.allclose(dec2,[1,1],atol=1e-6) and abs(g-np.exp(kap*Lc)*(kap+a)/kap*(1+uu))<1e-9 and abs(gm+(2*s/kap)*np.sinh(kap*Lc))<1e-9)
# B1
Lc=1.0; a=1.3; f=lambda k: k*np.cos(k*Lc)+a*np.sin(k*Lc); nroot=200000
ks=np.array([brentq(f,(j-0.5)*np.pi/Lc+1e-12,(j+0.5)*np.pi/Lc-1e-12) for j in range(1,2001)])
jbig=np.arange(2001,nroot+1); kb=(jbig-0.5)*np.pi/Lc+a/((jbig-0.5)*np.pi)                         # far roots: k L = (j - 1/2) pi + a L/(k L) + ...
kb=np.array(kb); 
for _ in range(3): kb=kb-f(kb)/(-kb*Lc*np.sin(kb*Lc)+np.cos(kb*Lc)+a*Lc*np.cos(kb*Lc))
kall=np.concatenate([ks,kb]); om2=kall**2+a*a
def gfun(s):
    kp=np.hypot(s,a); return 2*np.cosh(kp*Lc)+2*a/kp*np.sinh(kp*Lc)
vals=[]
for s in (0.5,2.0,6.0):
    tail=np.exp(s*s*Lc**2/(np.pi**2*(nroot)))                                                    # the roots beyond the last one kept
    vals.append((np.exp(np.sum(np.log1p(s*s/om2)))*tail,gfun(s)/gfun(0)))
ok("B1. aL = 1.3, %d patterns: prod (1 + s^2/w_j^2) = %s; g(s)/g(0) = %s"%(nroot,np.round([v[0] for v in vals],4),np.round([v[1] for v in vals],4)),
   all(abs(v[0]/v[1]-1)<2e-4 for v in vals))
def Egap(aL,inside=+1,pref=-1/np.pi):
    fn=lambda s: np.log(1+inside*((np.hypot(s,aL)-aL)/(np.hypot(s,aL)+aL) if aL>0 else 1.0)*np.exp(-2*np.hypot(s,aL))) if s>0 or aL>0 else np.log(2.0) if inside>0 else -50.
    return pref*quad(fn,0,60,limit=400)[0]
E=[Egap(x) for x in (0.5,1.3,2.0)]; E0=Egap(0.0)
ok("B2. E = -(1/pi) int ln(1 + u) ds, L = 1: aL = 0.5, 1.3, 2: %s (note: -0.01905422, -0.00243490, -0.00048035); a = 0: %.8f = -pi/24 = %.8f"
   %(np.round(E,8),E0,-np.pi/24), np.allclose(E,[-0.01905422,-0.00243490,-0.00048035],atol=2e-8) and abs(E0+np.pi/24)<1e-8)
# C1
ss=np.array([0.2,1.0,3.0]); L1=1.0; f0=np.exp(-2*ss*L1)/(1+np.exp(-2*ss*L1))
ok("C1. per slot Z = 1 + u: walkers 0 or 1, share f = u/(1+u); at a = 0, s = %s: f = %s = 1/(e^(2sL) + 1) = %s, VI.8 (2) with clock length 2L"
   %(ss,np.round(f0,5),np.round(1/(np.exp(2*ss*L1)+1),5)), np.allclose(f0,1/(np.exp(2*ss*L1)+1)))
# C2: per pair of tilts +s, -s
u=sp.symbols('u'); rows=[]
for name,inside,expo in (("walk's walls (-1), each pattern filled once",1+u,2),("walk's walls (-1), zero-point",1+u,-1),
                         ("round trip +1, zero-point (light)",1-u,-1),("round trip +1, each pattern filled once",1-u,2)):
    co=[sp.series(inside**expo,u,0,7).removeO().coeff(u,n) for n in range(7)]; rows.append((name,co,all(c>=0 for c in co)))
ok("C2. weights of N = 0..6 walkers round the closed clock: "+"; ".join("%s: %s%s"%(n,[int(c) for c in co],"" if good else " NOT A COUNT") for n,co,good in rows),
   [good for _,_,good in rows]==[True,False,True,False])
Es=[Egap(0.0,+1,-1/np.pi),Egap(0.0,+1,+1/(2*np.pi)),quad(lambda s: np.log(1-np.exp(-2*s)),0,60)[0]/(2*np.pi),-quad(lambda s: np.log(1-np.exp(-2*s)),0,60)[0]/np.pi]
ok("C3. a = 0, L = 1, the same four: E = %s = -pi/24, +pi/48, -pi/24, +pi/12: the counts attract, the others repel"%np.round(Es,6),
   np.allclose(Es,[-np.pi/24,np.pi/48,-np.pi/24,np.pi/12],atol=1e-7))
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
