"""The 3+1 lines on the forward/backward counters, read as a walk (question of 18 Nov 2026).
y = (F_t,F_x,F_y,F_z | B_t,B_x,B_y,B_z): F_t=u1, F_x=v1, F_y=v4, F_z=-u4, B_t=-v3, B_x=u3, B_y=-u2, B_z=-v2 (IV.5a/IV.5b).
P lines in t:  d_t y = -c(A_x d_x + A_y d_y + A_z d_z) y + a T y - a A_z y   (the last term is the loss, as in 1+1).
 1. the map gives A_z = diag(1,-1), A_x = [[0,Gx],[Gx^T,0]], A_y = [[0,Gy],[Gy^T,0]], T = [[0,K],[K,0]] with the Gx, Gy, K of the chat
 2. IV.10's exact x-coin e^{-c tau A_x d_x}, tau = h/c, on these counters: every counter keeps 1/2 from x-h and 1/2 from x+h,
    and swaps time sense with 1/2 from each side, + from one side and - from the other; labels: x-swap t<->y, x<->z; y-swap t<->x, y<->z; flip t<->x, y<->z
 3. last message's tick (sideways as a bare difference, nothing kept from the sides) = exact tick + O(h^2) on smooth data,
    but as a step on a lattice it grows (spectral radius > 1); the exact tick without loss keeps lengths
 4. x-swap then y-swap returns to the same time sense with the label turned; the other order gives minus that (IV.4c (H))
 5. continuous time, hops of length l in x and y: signed jump rates c/(2l); one walker with a sign label reproduces the lines with
    Q = e^{(2c/l + a) t}(P+ - P-): loss rate 2c/l + a (1+1: a). Frequencies -> sqrt(a^2 + c^2 k^2) as l -> 0.
"""
import numpy as np, itertools
from scipy.linalg import expm
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); Z=np.zeros((4,4))
blk=lambda M: np.block([[M,Z],[Z,M]])
A8=[blk(M) for M in (Ax,Ay,Az)]; T8=blk(T)
# X = (u1..u4, v1..v4), indices 0..7 ; y = R X
rows=[(0,1),(4,1),(7,1),(3,-1),(6,-1),(2,1),(1,-1),(5,-1)]
R=np.zeros((8,8))
for r,(j,s) in enumerate(rows): R[r,j]=s
tA=[R@M@R.T for M in A8]; tT=R@T8@R.T
Gx=np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]],float); Gy=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,-1],[0,0,1,0]],float)
K=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0]],float); I4=np.eye(4)
off=lambda G: np.block([[Z,G],[G.T,Z]])
ok("1. forward/backward map: A_z = diag(1,-1): %s; A_x: %s; A_y: %s; T = [[0,K],[K,0]]: %s"%(
   np.allclose(tA[2],np.block([[I4,Z],[Z,-I4]])),np.allclose(tA[0],off(Gx)),np.allclose(tA[1],off(Gy)),np.allclose(tT,np.block([[Z,K],[K,Z]]))),
   np.allclose(tA[2],np.block([[I4,Z],[Z,-I4]])) and np.allclose(tA[0],off(Gx)) and np.allclose(tA[1],off(Gy)) and np.allclose(tT,np.block([[Z,K],[K,Z]])))
# 2. coin: e^{-c tau A d} f(x) = 1/2(1+A) f(x-h) + 1/2(1-A) f(x+h)
lab="txyz"
def pattern(G):
    return sorted({tuple(sorted((lab[i],lab[j]))) for i in range(4) for j in range(4) if G[i,j]!=0})
fromleft=0.5*(np.eye(8)+tA[0]); fromright=0.5*(np.eye(8)-tA[0])
keep_ok=np.allclose(np.diag(fromleft),0.5) and np.allclose(np.diag(fromright),0.5)
swapL=fromleft[:4,4:]; swapR=fromright[:4,4:]
ok("2. x-coin: keeps 1/2 from each side: %s; swap from left = +Gx/2, from right = -Gx/2: %s; same-time-sense entries besides keep: %s; "
   "labels x-swap %s, y-swap %s, flip %s"%(keep_ok,np.allclose(swapL,Gx/2) and np.allclose(swapR,-Gx/2),
   np.abs(fromleft[:4,:4]-0.5*I4).max(),pattern(Gx),pattern(Gy),pattern(K)),
   keep_ok and np.allclose(swapL,Gx/2) and np.allclose(swapR,-Gx/2) and pattern(Gx)==[('t','y'),('x','z')] and pattern(Gy)==[('t','x'),('y','z')] and pattern(K)==[('t','x'),('y','z')])
# 3. on a mode e^{i k.x}: shift f(x+h) -> e^{ikh} f
def exact_tick(k,h,a,loss=True):
    c=1; tau=h/c
    S=[0.5*(np.eye(8)+tA[j])*np.exp(-1j*k[j]*h)+0.5*(np.eye(8)-tA[j])*np.exp(1j*k[j]*h) for j in range(3)]
    flip=np.cos(a*tau)*np.eye(8)+np.sin(a*tau)*tT
    L=expm(-a*tau*tA[2]) if loss else np.eye(8)
    return L@flip@S[2]@S[1]@S[0]
def last_tick(k,h,a):
    c=1; tau=h/c
    Sz=0.5*(np.eye(8)+tA[2])*np.exp(-1j*k[2]*h)+0.5*(np.eye(8)-tA[2])*np.exp(1j*k[2]*h)       # F from z-h, B from z+h
    diag=np.block([[(1-a*tau)*I4,Z],[Z,(1+a*tau)*I4]])
    side=sum(-tA[j]*0.5*(np.exp(1j*k[j]*h)-np.exp(-1j*k[j]*h)) for j in range(2))          # -1/2 A [f(x+h)-f(x-h)]
    return diag@Sz + a*tau*tT + side
k=np.array([0.7,-0.4,0.3]); errs=[]
for h in (0.02,0.01,0.005):
    errs.append(np.abs(exact_tick(k,h,1.0)-last_tick(k,h,1.0)).max())
rads=[]; 
for h in (0.1,0.05):
    rr=0
    for kk in itertools.product(np.linspace(-np.pi/h,np.pi/h,13),repeat=2):
        kv=np.array([kk[0],kk[1],0.0]); rr=max(rr,np.abs(np.linalg.eigvals(last_tick(kv,h,0.0))).max())
    rads.append(rr)
un=max(np.abs(np.abs(np.linalg.eigvals(exact_tick(np.random.default_rng(1).normal(size=3)*5,0.1,1.0,loss=False)))-1).max() for _ in range(5))
ok("3. last tick vs exact tick on a mode: %.1e, %.1e, %.1e (ratio %.2f, %.2f: O(h^2)); last tick taken literally, a = 0: spectral radius %.3f, %.3f (> 1, grows); "
   "exact tick without loss: |eigenvalue| - 1 = %.0e"%(*errs,errs[0]/errs[1],errs[1]/errs[2],*rads,un),
   abs(errs[0]/errs[1]-4)<0.3 and min(rads)>1.2 and un<1e-12)
# 4. double swap
xy=Gy@Gx.T; yx=Gx@Gy.T     # F <- (y-swap) B <- (x-swap) F : F block of A_y A_x is Gy Gx^T
ok("4. x-swap then y-swap, forward back to forward: Gy Gx^T = %s (a label turn, square %s); other order = minus it: %s"%(
   xy.astype(int).tolist(),np.diag(xy@xy).astype(int).tolist(),np.allclose(yx,-xy)), np.allclose(yx,-xy) and np.allclose(xy@xy,-I4))
# 5. continuous time, sites of spacing l in x and y on a small periodic lattice, z mode k_z
def generator(l,a,kz,n):
    c=1; N=n*n; G=np.zeros((8*N,8*N),complex); idx=lambda i,j: ((i%n)*n+(j%n))
    for i,j in itertools.product(range(n),repeat=2):
        s=idx(i,j)
        G[8*s:8*s+8,8*s:8*s+8]+= -1j*c*kz*tA[2] + a*tT
        for ax,(di,dj) in enumerate(((1,0),(0,1))):
            sp=idx(i+di,j+dj); sm=idx(i-di,j-dj)   # -c A [f(x+l)-f(x-l)]/(2l): row s takes from sp with -c/2l A, from sm with +c/2l A
            G[8*s:8*s+8,8*sp:8*sp+8]+= -c/(2*l)*tA[ax]; G[8*s:8*s+8,8*sm:8*sm+8]+= c/(2*l)*tA[ax]
    return G
l,a,kz,n=0.5,1.0,0.0,4; G=generator(l,a,kz,n).real
offd=G-np.diag(np.diag(G)); rate=np.abs(offd).sum(0)
Gp,Gm=np.maximum(offd,0),np.maximum(-offd,0); D=np.block([[Gp,Gm],[Gm,Gp]]); D-=np.diag(D.sum(0))    # sign-label walker: a true jump process
t=0.9; st=np.zeros(2*G.shape[0]); st[0]=1; Pr=expm(D*t)@st; Q=expm(G*t)[:,0]
lam=rate[0]
err5=np.abs(np.exp(lam*t)*(Pr[:G.shape[0]]-Pr[G.shape[0]:])-Q).max()
skew=np.abs(G+G.T).max()
fr=[]
for l_ in (0.2,0.1,0.05):
    kx,ky=0.8,-0.5
    Gk=-1j*(tA[0]*np.sin(kx*l_)/l_+tA[1]*np.sin(ky*l_)/l_+tA[2]*0.3)+a*tT
    fr.append(np.abs(np.abs(np.linalg.eigvals(Gk).imag).max()-np.sqrt(a*a+kx*kx+ky*ky+0.09)))
ok("5. hops of length l = %.1f: jump rate out of every counter %.3f (= 2c/l + a = %.3f, same for all: %s); sign-label walker with "
   "e^{(2c/l+a)t}(P+ - P-) = the lines to %.1e; generator antisymmetric (lengths kept) to %.0e; frequency error at l = 0.2, 0.1, 0.05: %.1e %.1e %.1e"
   %(l,lam,2/l+a,np.ptp(rate)<1e-12,err5,skew,*fr), abs(lam-(2/l+a))<1e-12 and np.ptp(rate)<1e-12 and err5<1e-10 and skew<1e-12 and fr[2]<fr[1]<fr[0])
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
