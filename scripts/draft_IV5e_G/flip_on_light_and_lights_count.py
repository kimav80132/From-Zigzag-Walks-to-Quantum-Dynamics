"""Checks for the draft's block "Proposed for IV.5e, a new part (G): what the flip does to light, and light's count" (24 Nov 2026).
Document's matrices.  A frame M is a combination of the eight B8 = 1, R_yz, R_zx, R_xy, w, A_x, A_y, A_z; light's six numbers are N = E.A + B.R.
The flip on a frame (IV.5b (12), IV.5e (E)): Fl(M) = T M T^-1 R_yz: a reflection of the time axis, T M T^-1, and a quarter-turn in the own plane, R_yz on the right.
 F1. (1): reflection twice = +M; quarter-turn twice = -M; Fl twice = -M
 F2. (2): T A_k T^-1 = -A_k, T R T^-1 = +R; in 1+1, S A_z S = -A_z
 F3. remark 3: T (N u) = (T N T^-1)(T u); T N alone has no part on the eight (it is neither light nor a frame)
 F4. (4): Sigma = M R_yz Mbar is made of the six only; it does not change under the turn in the own plane M -> M e^(theta R_yz); Sigma(Fl M) = T Sigma(M) T^-1
 W1-W6. (3), (5), (6) and the table of (D): the reflection on light at a wall; pair form = the swap; the gap's table; the note's 3+1 wall
 C1-C4. (7)-(9): once and twice under a boost; totals over a pulse; intensity / frequency = field x potential; the count of one oscillation
"""
import numpy as np
from scipy.linalg import expm
rng=np.random.default_rng(2); fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float)
A=[Ax,Ay,Az]; I4=np.eye(4); w=Ax@Ay@Az; R=[w@Ax,w@Ay,w@Az]; Ti=np.linalg.inv(T)
def read(N): return np.array([np.trace(a.T@N)/4 for a in A]),np.array([np.trace(r.T@N)/4 for r in R]),np.trace(N)/4,np.trace(w.T@N)/4
def make(E,B,s=0.,p=0.): return sum(e*a for e,a in zip(E,A))+sum(b*r for b,r in zip(B,R))+s*I4+p*w
B8=[I4]+R+[w]+A; B16=B8+[X@T for X in B8]
def comps16(X): return np.array([np.trace(Y.T@X)/4 for Y in B16])
def bar(M): return T@M.T@Ti                                             # the reverse: 1, w kept; A, R with the other sign
cf=rng.normal(size=8); Mf=sum(c*X for c,X in zip(cf,B8)); Ryz=R[0]
Fl=lambda M: T@M@Ti@Ryz
ok("F0. bar(M) = T M^T T^-1 keeps 1 and w and reverses the sign of A_k and R", all(np.allclose(bar(X),s*X) for X,s in zip(B8,[1,-1,-1,-1,1,-1,-1,-1])))
ok("F1. reflection twice: +M; quarter-turn twice: -M; the flip twice: -M", np.allclose(T@(T@Mf@Ti)@Ti,Mf) and np.allclose(Mf@Ryz@Ryz,-Mf) and np.allclose(Fl(Fl(Mf)),-Mf))
S2_=np.array([[0,1],[1,0]],float); Az2=np.diag([1.,-1])
ok("F2. T A_k T^-1 = -A_k, T R T^-1 = +R; in 1+1 S A_z S = -A_z", all(np.allclose(T@a@Ti,-a) for a in A) and all(np.allclose(T@r@Ti,r) for r in R) and np.allclose(S2_@Az2@S2_,-Az2))
Nl=make(rng.normal(size=3),rng.normal(size=3)); ucol=rng.normal(size=4); c1=comps16(T@Nl); c2=comps16(T@Nl@Ti)
ok("F3. T (N u) = (T N T^-1)(T u); T N alone: largest part on the eight %.0e (it sits on the other eight); T N T^-1: parts on 1, w and on the other eight %.0e"
   %(np.max(np.abs(c1[:8])),max(abs(c2[0]),abs(c2[4]),np.max(np.abs(c2[8:])))), np.allclose(T@(Nl@ucol),(T@Nl@Ti)@(T@ucol)) and np.max(np.abs(c1[:8]))<1e-12 and max(abs(c2[0]),abs(c2[4]),np.max(np.abs(c2[8:])))<1e-12)
Sig=lambda M: M@Ryz@bar(M); th=0.83; cs=comps16(Sig(Mf))
ok("F4. Sigma = M R_yz Mbar: parts on 1, w and the other eight %.0e (the six only); unchanged by M -> M e^(theta R_yz) (%.0e); Sigma(Fl M) = T Sigma(M) T^-1 (%.0e)"
   %(max(abs(cs[0]),abs(cs[4]),np.max(np.abs(cs[8:]))),np.max(np.abs(Sig(Mf@expm(th*Ryz))-Sig(Mf))),np.max(np.abs(Sig(Fl(Mf))-T@Sig(Mf)@Ti))),
   max(abs(cs[0]),abs(cs[4]),np.max(np.abs(cs[8:])))<1e-12 and np.allclose(Sig(Mf@expm(th*Ryz)),Sig(Mf)) and np.allclose(Sig(Fl(Mf)),T@Sig(Mf)@Ti))
E0=rng.normal(size=3); B0=rng.normal(size=3); N=make(E0,B0,0.3,0.7); E1,B1,s1,p1=read(T@N@Ti)
ok("W1. T N T^-1: E -> -E, B -> B, s -> s, p -> -p", np.allclose(E1,-E0) and np.allclose(B1,B0) and abs(s1-0.3)<1e-12 and abs(p1+0.7)<1e-12)
n=np.array([0,0,1.]); E=np.array([0.8,-0.5,0.]); B=np.cross(n,E); Nin=make(E,B); Eo,Bo,_,_=read(T@Nin@Ti)
ok("W2. wave along +z (B = n x E) -> E_out = -E, B_out = B = (-n) x E_out: a wave along -z; at the wall E_in + E_out = %s, B_in + B_out = 2 B"%np.round(E+Eo,12),
   np.allclose(Bo,np.cross(-n,Eo)) and np.allclose(E+Eo,0) and np.allclose(B+Bo,2*B))
u=rng.normal(size=4)
ok("W3. T T u = -u;  (T T) N (T T)^-1 = +N", np.allclose(T@T@u,-u) and np.allclose(T@T@N@Ti@Ti,N))
f=B[1]+E[0]; b=B[1]-E[0]; f2=Bo[1]+Eo[0]; b2=Bo[1]-Eo[0]
ok("W4. pair form: (f, b) = (%.2f, %.2f) -> (%.2f, %.2f): the swap, no sign"%(f,b,f2,b2), abs(f2-b)<1e-12 and abs(b2-f)<1e-12)
T2=np.array([[0,1],[-1,0]],float); S2=np.array([[0,1],[1,0]],float)
def table(L,coinL,coinR):
    ns=L+1; dim=2*ns; H=np.zeros((dim,dim))
    for x in range(ns):
        if x+1<ns: H[2*(x+1),2*x]=1
        if x-1>=0: H[2*(x-1)+1,2*x+1]=1
    C=np.eye(dim); C[0:2,0:2]=coinL; C[2*L:2*L+2,2*L:2*L+2]=coinR
    keep=[0]+[i for x in range(1,L) for i in (2*x,2*x+1)]+[2*L+1]; return (C@H)[np.ix_(keep,keep)]
L=6; us=np.array([0.3,0.7,1.2]); res={}
for name,cl,cr in (("swap, swap",S2,S2),("flip, flip",T2,T2),("swap, minus swap",S2,-S2)):
    U=table(L,cl,cr); res[name]=(np.array([np.linalg.det(np.eye(2*L)-x*U) for x in us]),np.linalg.matrix_power(U,2*L))
ok("W5. gap of %d: walls = swap: det(1 - uU) = 1 - u^(2N), U^(2N) = +1; walls = flip: 1 + u^(2N), -1; swap and minus swap: 1 + u^(2N), -1"%L,
   np.allclose(res["swap, swap"][0],1-us**(2*L)) and np.allclose(res["swap, swap"][1],np.eye(2*L)) and np.allclose(res["flip, flip"][0],1+us**(2*L))
   and np.allclose(res["flip, flip"][1],-np.eye(2*L)) and np.allclose(res["swap, minus swap"][0],1+us**(2*L)))
W=Az@T; Wi=np.linalg.inv(W); E2,B2,_,_=read(W@make(E0,B0)@Wi); both=W@W@make(E0,B0)@Wi@Wi; mixed=W@(T@Nin@Ti)@Wi; Em,Bm,_,_=read(mixed)
ok("W6. (A_z T) N (A_z T)^-1: E -> (E_x, E_y, -E_z), B -> (-B_x, -B_y, B_z): the image in the wall z = const; twice: +N; a T-wall then an (A_z T)-wall, wave head on: -N",
   np.allclose(E2,[E0[0],E0[1],-E0[2]]) and np.allclose(B2,[-B0[0],-B0[1],B0[2]]) and np.allclose(both,make(E0,B0)) and np.allclose(Em,-E) and np.allclose(Bm,-B))
# C1
eta=0.9; nvec=rng.normal(size=3); nvec/=np.linalg.norm(nvec); nA=sum(a*b for a,b in zip(nvec,A)); val,vec=np.linalg.eigh(nA); P=vec[:,val>0.5]
uu=P@rng.normal(size=2); vv=P@rng.normal(size=2); S=expm(0.5*eta*nA); Np=np.outer(uu,vv)@T; Ea,Ba,_,_=read(Np); Eb,Bb,_,_=read(S@Np@np.linalg.inv(S))
ok("C1. boost exp(eta n.A / 2), eta = 0.9: column x %.5f = e^(eta/2) = %.5f; light's E, B x %.5f = e^(eta) = %.5f"
   %(np.linalg.norm(S@uu)/np.linalg.norm(uu),np.exp(eta/2),np.linalg.norm(Eb)/np.linalg.norm(Ea),np.exp(eta)), np.allclose(S@uu,np.exp(eta/2)*uu) and np.allclose(Eb,np.exp(eta)*Ea) and np.allclose(Bb,np.exp(eta)*Ba))
# C2, C3: a pulse on a line
M=2**14; Lx=400.0; x=(np.arange(M)-M//2)*Lx/M; dx=Lx/M; D=np.exp(eta)
def pulse(y): return np.exp(-y*y/(2*6.0**2))*np.cos(1.3*y+0.4)
def stats(g):
    G=np.fft.rfft(g)*dx; k=2*np.pi*np.fft.rfftfreq(M,dx); dk=k[1]-k[0]; pw=np.abs(G[1:])**2; kk=k[1:]
    return np.sum(g*g)*dx, np.sum(pw*kk)/np.sum(pw), np.sum(pw/kk)*dk/np.pi                         # total of squares; mean frequency; sum over modes of |g_k|^2 / k
g0=pulse(x); gw=np.sqrt(D)*pulse(D*x); gl=D*pulse(D*x)
t0,f0,c0=stats(g0); tw,fw,cw=stats(gw); tl,fl,cl=stats(gl)
ok("C2. pulse boosted (e^eta = %.4f): frequency x %.4f; total of squares: walker x %.6f, light x %.4f"%(D,fl/f0,tw/t0,tl/t0),
   abs(fl/f0-D)<1e-6 and abs(tw/t0-1)<1e-9 and abs(tl/t0-D)<1e-6)
Pk=np.fft.rfft(gl)*dx; k=2*np.pi*np.fft.rfftfreq(M,dx); pot=np.zeros_like(Pk); pot[1:]=Pk[1:]/(1j*k[1:])                    # field = d(potential)/dx
fp=np.sum(np.abs(Pk[1:]*np.conj(pot[1:])))*(k[1]-k[0])/np.pi
ok("C3. light's squares divided by the frequency, mode by mode: %.6f before, %.6f after the boost (ratio %.6f); it equals the sum over modes of |field x potential| = %.6f"
   %(c0,cl,cl/c0,fp), abs(cl/c0-1)<1e-6 and abs(fp-cl)<1e-9)
wt=1.3; series=sum(np.exp(-(Nn+0.5)*wt) for Nn in range(400)); g_,d_=np.exp(wt),np.exp(-wt)
ok("C4. w tau = 1.3: |det(1 - L)|^(-1/2) = %.8f = 1/(2 sinh(w tau/2)) = %.8f = sum_N e^(-(N+1/2) w tau) = %.8f; first weights %s"
   %(abs((1-g_)*(1-d_))**-0.5,1/(2*np.sinh(wt/2)),series,np.round([np.exp(-(Nn+0.5)*wt) for Nn in range(4)],4)), abs(abs((1-g_)*(1-d_))**-0.5-series)<1e-12)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
