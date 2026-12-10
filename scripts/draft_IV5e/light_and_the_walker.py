"""Checks for the draft section IV.5e, "Light and the walker: the plane across the motion, and the standard notation" (21 Nov 2026).
The document's letters: A_k (direction matrices), R_yz, R_zx, R_xy (turns), omega = A_x A_y A_z, the frame M of IV.5b (9), M~ = T M T^-1,
Mbar (six plane turns reversed), the walker's own plane (y,z) (IV.5b (12): d_t M = -c A.grad M - a M~ R_yz).  c = 1.
Item numbers are those of the draft section.
"""
import numpy as np
from scipy.linalg import expm
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
rng=np.random.default_rng(55)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4); Z4=np.zeros((4,4))
A=[Ax,Ay,Az]; om=Ax@Ay@Az; Ryz,Rzx,Rxy=Ay@Az,Az@Ax,Ax@Ay; R=[Ryz,Rzx,Rxy]
B8=[I4,Ryz,Rzx,Rxy,om,Ax,Ay,Az]; sgn=np.array([1,-1,-1,-1,1,-1,-1,-1])
Mof=lambda n: sum(n[i]*B8[i] for i in range(8)); coords=lambda M: np.array([np.trace(Bk.T@M)/4 for Bk in B8])
bar=lambda M: Mof(sgn*coords(M)); til=lambda M: T@M@np.linalg.inv(T); dot=lambda v,Ms: sum(v[k]*Ms[k] for k in range(3))
parts=lambda M: (coords(M)[5:8],coords(M)[1:4],coords(M)[0],coords(M)[4])           # E = d, B = s, s_t, d_t
flip=lambda M: -til(M)@Ryz
h=0.5
Nm=np.array([[h,0,0,0,0,0,-h,0],[0,0,h,0,h,0,0,0],[0,-h,0,0,0,0,0,h],[0,0,0,-h,0,-h,0,0],[0,0,0,-h,0,h,0,0],[0,h,0,0,0,0,0,h],[0,0,h,0,-h,0,0,0],[h,0,0,0,0,0,h,0]])
Ni=np.linalg.inv(Nm); blk=lambda M: np.block([[M,Z4],[Z4,M]]); A8=[blk(M) for M in A]; T8=blk(T); R8=[blk(M) for M in R]; J8=np.block([[Z4,-I4],[I4,Z4]])
op=lambda f: np.array([coords(f(Bk)) for Bk in B8]).T                                # 8x8 matrix, on n, of a linear map on M
eps=np.zeros((3,3,3)); eps[0,1,2]=eps[1,2,0]=eps[2,0,1]=1; eps[0,2,1]=eps[2,1,0]=eps[1,0,2]=-1
print("(A) the standard notation")
e=max(np.abs(A[i]@A[j]-((i==j)*I4+sum(eps[i,j,k]*om@A[k] for k in range(3)))).max() for i in range(3) for j in range(3))
ok("A1. A_i A_j = delta_ij + eps_ijk omega A_k (the Pauli algebra with sigma_k = A_k, I = omega) (%.0e); omega commutes with the A's, omega^2 = -identity; R_yz, R_zx, R_xy = omega A_x, omega A_y, omega A_z (%.0e)"
   %(e,max(np.abs(R[k]-om@A[k]).max() for k in range(3))), e<1e-15 and np.allclose(om@om,-I4) and all(np.allclose(om@M,M@om) for M in A) and all(np.allclose(R[k],om@A[k]) for k in range(3)))
k=rng.normal(size=3); a=0.7
G_lines=Nm@(-1j*dot(k,A8)+a*T8)@Ni; G_frame=op(lambda M: -1j*dot(k,A)@M)+a*op(flip)
ok("A2. IV.5b (12), d_t M = -A.grad M - a M~ R_yz, is the eight lines on a mode e^{ik.x} (%.0e); M~ = T M T^-1 keeps 1 and the R's and reverses the A's and omega: %s"
   %(np.abs(G_lines-G_frame).max(),[int(round(coords(til(Bk))[i])) for i,Bk in enumerate(B8)]), np.abs(G_lines-G_frame).max()<1e-13)
X=rng.normal(size=8); M=Mof(Nm@X); rho=X@X; j=np.array([X@Mk@X for Mk in A8]); c=coords(M@M.T); u,v=X[:4],X[4:]; al=-u@T@v; ga=u@T@om@v; cb=coords(M@bar(M))
ok("A3. M M^T = rho/2 + (j/2).A (%.0e): count and flow are the frame times its transpose; M Mbar = alpha + gamma omega (%.0e); first column of M is u, third is -v (%.0e)"
   %(max(abs(c[0]-rho/2),np.abs(c[5:8]-j/2).max(),np.abs(c[1:5]).max()),max(abs(cb[0]-al),abs(cb[4]-ga),np.abs(np.delete(cb,[0,4])).max()),max(np.abs(M[:,0]-u).max(),np.abs(M[:,2]+v).max())),
   max(abs(c[0]-rho/2),np.abs(c[5:8]-j/2).max(),np.abs(c[1:5]).max())<1e-13 and max(abs(cb[0]-al),abs(cb[4]-ga),np.abs(np.delete(cb,[0,4])).max())<1e-13 and np.allclose(M[:,0],u) and np.allclose(M[:,2],-v))
th=0.6; S=expm(-th/2*Rxy); eta=0.8; L=expm(eta/2*Ax)
ok("A4. a turn by theta about z is S = e^{-theta R_xy/2}: S A_x Sbar = cos A_x + sin A_y (%.0e), Sbar = S^-1 (%.0e); a run is L = e^{eta A_x/2}, Lbar = L^-1 (%.0e)"
   %(np.abs(S@Ax@bar(S)-(np.cos(th)*Ax+np.sin(th)*Ay)).max(),np.abs(bar(S)@S-I4).max(),np.abs(bar(L)@L-I4).max()), np.allclose(S@Ax@bar(S),np.cos(th)*Ax+np.sin(th)*Ay) and np.allclose(bar(S)@S,I4) and np.allclose(bar(L)@L,I4))
print("(B) a direction matrix and the plane across its line")
w1=0
for _ in range(30):
    n=rng.normal(size=3); n/=np.linalg.norm(n); w1=max(w1,np.abs(dot(n,A)@dot(n,A)-I4).max())
e1,e2=rng.normal(size=3),rng.normal(size=3); n=rng.normal(size=3); n/=np.linalg.norm(n); uu=(I4+dot(n,A))/2@rng.normal(size=4); ud=(I4-dot(n,A))/2@rng.normal(size=4)
ok("B1-B2. (n.A)^2 = identity on 30 random lines (%.0e); (e.A)(e'.A) = e.e' + omega (e x e').A (%.0e); on a column going up the line n, (n.R) u = omega u (%.0e), going down, -omega u (%.0e)"
   %(w1,np.abs(dot(e1,A)@dot(e2,A)-((e1@e2)*I4+om@dot(np.cross(e1,e2),A))).max(),np.abs(dot(n,R)@uu-om@uu).max(),np.abs(dot(n,R)@ud+om@ud).max()),
   w1<1e-13 and np.abs(dot(e1,A)@dot(e2,A)-((e1@e2)*I4+om@dot(np.cross(e1,e2),A))).max()<1e-13 and np.abs(dot(n,R)@uu-om@uu).max()<1e-13 and np.abs(dot(n,R)@ud+om@ud).max()<1e-13)
print("(C) no flip rate: the six obey Maxwell's equations")
def maxwell(k):
    G=np.zeros((8,8),complex); ik=1j*np.array(k); cross=lambda v: np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    G[0,5:8]=-ik; G[4,1:4]=-ik; G[1:4,4]=-ik; G[1:4,5:8]=-cross(ik); G[5:8,0]=-ik; G[5:8,1:4]=cross(ik); return G
ok("C3. a = 0: the eight lines on n are d_t s = -grad d_t - curl d, d_t d = -grad s_t + curl s, d_t s_t = -div d, d_t d_t = -div s (%.0e): with s_t = d_t = 0, Maxwell with E = d, B = s"
   %np.abs(Nm@(-1j*dot(k,A8))@Ni-maxwell(k)).max(), np.abs(Nm@(-1j*dot(k,A8))@Ni-maxwell(k)).max()<1e-14)
nn=Nm@X; nn[0]=0; nn[4]=0; X0=Ni@nn; s_,d_=nn[1:4],nn[5:8]; u0,v0=X0[:4],X0[4:]
ok("C4. with s_t = d_t = 0: count = 2(|s|^2 + |d|^2) (%.0e), flow = 4 d x s (%.0e), alpha = |s|^2 - |d|^2 (%.0e), gamma = -2 s.d (%.0e)"
   %(abs(X0@X0-2*(s_@s_+d_@d_)),np.abs(np.array([X0@Mk@X0 for Mk in A8])-4*np.cross(d_,s_)).max(),abs(-u0@T@v0-(s_@s_-d_@d_)),abs(u0@T@om@v0+2*s_@d_)),
   abs(X0@X0-2*(s_@s_+d_@d_))<1e-13 and np.abs(np.array([X0@Mk@X0 for Mk in A8])-4*np.cross(d_,s_)).max()<1e-13 and abs(-u0@T@v0-(s_@s_-d_@d_))<1e-13 and abs(u0@T@om@v0+2*s_@d_)<1e-13)
Fz=(I4+Az)@Ax; E,B,st,dt=parts(Fz)
ok("C5. the wave along z polarized along x: M = (1 + A_z) A_x = A_x + R_zx (%.0e): E = %s, B = %s; A_z M = M (%.0e), R_xy M = omega M (%.0e), M Mbar = 0 (%.0e)"
   %(np.abs(Fz-(Ax+Rzx)).max(),E,B,np.abs(Az@Fz-Fz).max(),np.abs(Rxy@Fz-om@Fz).max(),np.abs(Fz@bar(Fz)).max()), np.allclose(Fz,Ax+Rzx) and np.allclose(Az@Fz,Fz) and np.allclose(Rxy@Fz,om@Fz) and np.allclose(Fz@bar(Fz),0))
print("(D) once or twice")
F2=S@Fz@bar(S); E2,B2,_,_=parts(F2); F1=S@Fz; E1,B1,st1,dt1=parts(F1)
ok("D6. the turn S by theta = %.1f on the wave: from both sides S M Sbar = e^{-theta omega} M (%.0e), E turned by %.3f; from one side S M = e^{-(theta/2) omega} M (%.0e), E turned by %.3f"
   %(th,np.abs(F2-expm(-th*om)@Fz).max(),np.arctan2(E2[1],E2[0]),np.abs(F1-expm(-th/2*om)@Fz).max(),np.arctan2(E1[1],E1[0])),
   np.allclose(F2,expm(-th*om)@Fz) and abs(np.arctan2(E2[1],E2[0])-th)<1e-12 and np.allclose(F1,expm(-th/2*om)@Fz) and abs(np.arctan2(E1[1],E1[0])-th/2)<1e-12)
Ly=expm(eta/2*Ay); Fg=Mof(np.concatenate([[0],rng.normal(size=3),[0],rng.normal(size=3)])); Eg,Bg,_,_=parts(Fg); vv=np.array([0,np.tanh(eta),0]); g=np.cosh(eta); nh=np.array([0,1.,0])
par=lambda V: (V@nh)*nh; Eb=[par(Eg)+g*((Eg-par(Eg))+s*np.cross(vv,Bg)) for s in (1,-1)]; Bb=[par(Bg)+g*((Bg-par(Bg))-s*np.cross(vv,Eg)) for s in (1,-1)]
Et,Bt,st2,dt2=parts(Ly@Fg@bar(Ly)); Eo,Bo,st3,dt3=parts(Ly@Fg)
ok("D7. a run from both sides keeps a pure six a pure six (s_t, d_t: %.0e) and mixes E and B by the usual rule for fields (%.0e); from one side it makes s_t = %.3f, d_t = %.3f"
   %(max(abs(st2),abs(dt2)),min(max(np.abs(Et-Eb[i]).max(),np.abs(Bt-Bb[i]).max()) for i in (0,1)),st3,dt3), max(abs(st2),abs(dt2))<1e-13 and min(max(np.abs(Et-Eb[i]).max(),np.abs(Bt-Bb[i]).max()) for i in (0,1))<1e-13 and abs(st3)+abs(dt3)>1e-3)
Sm=[-1j*eps[q] for q in range(3)]; n=rng.normal(size=3); n/=np.linalg.norm(n)
ok("D8. light's direction matrices S_k (i d_t F = (S.k) F for F = E + iB): values of S.n = %s, (S.n)^2 = identity - n n^T (%.0e); the walker's: (n.A)^2 = identity"
   %(np.round(np.sort(np.linalg.eigvalsh(dot(n,Sm))),12),np.abs(dot(n,Sm)@dot(n,Sm)-(np.eye(3)-np.outer(n,n))).max()), np.abs(dot(n,Sm)@dot(n,Sm)-(np.eye(3)-np.outer(n,n))).max()<1e-14)
b=0.37; chi=np.array([np.cos(b),np.sin(b)]); m=lambda q: np.array([[np.cos(2*q),np.sin(2*q)],[np.sin(2*q),-np.cos(2*q)]]); up,dn=[0,3],[1,2]
ok("D9. beam along z on four real counters: A_x, A_y carry the up column (u1,u4) to the down column (u2,u3) by m(0), m(45 deg) (%.0e); 2 chi chi^T - 1 = m(b) (%.0e)"
   %(max(np.abs(Ax[np.ix_(dn,up)]-m(0)).max(),np.abs(Ay[np.ix_(dn,up)]-m(np.pi/4)).max()),np.abs(2*np.outer(chi,chi)-np.eye(2)-m(b)).max()), np.allclose(Ax[np.ix_(dn,up)],m(0)) and np.allclose(Ay[np.ix_(dn,up)],m(np.pi/4)) and np.allclose(2*np.outer(chi,chi)-np.eye(2),m(b)))
print("(E) the flip")
Pm,Fm=op(til),op(flip); Lm=[op(lambda M_,Sx=Sx: Sx@M_) for Sx in A]; Sk=dot(k,Lm); Om=op(lambda M_: om@M_)
ok("E10. on the eight: the reflection M~ has square +identity (%.0e), the flip -M~ R_yz square -identity (%.0e); both anticommute with a run on the left (%.0e) and with omega (%.0e); (-i k.A + a refl)^2 = -(k^2 - a^2) (%.0e), (-i k.A + a flip)^2 = -(k^2 + a^2) (%.0e)"
   %(np.abs(Pm@Pm-np.eye(8)).max(),np.abs(Fm@Fm+np.eye(8)).max(),max(np.abs(Y@Lq+Lq@Y).max() for Y in (Pm,Fm) for Lq in Lm),max(np.abs(Y@Om+Om@Y).max() for Y in (Pm,Fm)),
     np.abs((-1j*Sk+a*Pm)@(-1j*Sk+a*Pm)+(k@k-a*a)*np.eye(8)).max(),np.abs((-1j*Sk+a*Fm)@(-1j*Sk+a*Fm)+(k@k+a*a)*np.eye(8)).max()),
   np.allclose(Pm@Pm,np.eye(8)) and np.allclose(Fm@Fm,-np.eye(8)) and np.abs((-1j*Sk+a*Fm)@(-1j*Sk+a*Fm)+(k@k+a*a)*np.eye(8)).max()<1e-13 and np.abs((-1j*Sk+a*Pm)@(-1j*Sk+a*Pm)+(k@k-a*a)*np.eye(8)).max()<1e-13)
ep=I4+Ax; em=til(ep)@Ryz
def comp2(Mx,basis):
    Q=np.array([q.reshape(16) for q in basis]).T; cc=np.linalg.lstsq(Q,Mx.reshape(16),rcond=None)[0]; return cc,np.abs(Q@cc-Mx.reshape(16)).max()
cF=[comp2(flip(q),[ep,em]) for q in (ep,em)]; Kt=np.array([cF[0][0],cF[1][0]]).T; D=np.diag([1.,-1])
ok("E11. carriers along x: e_+ = 1 + A_x, e_- = (1 - A_x) R_yz (%.0e), A_x e_+- = +-e_+-; with M = Q_+ e_+ + Q_- e_- the flip term is %s on (Q_+, Q_-): III.5a (H); solved for d_x the exchange is %s: III.5a (F)"
   %(np.abs(em-(I4-Ax)@Ryz).max(),Kt.round(12).tolist(),(D@Kt).round(12).tolist()), np.allclose(em,(I4-Ax)@Ryz) and np.allclose(Ax@ep,ep) and np.allclose(Ax@em,-em) and max(cF[0][1],cF[1][1])<1e-13 and np.allclose(Kt,[[0,1],[-1,0]]) and np.allclose(D@Kt,[[0,1],[1,0]]))
worst=0
for _ in range(20):
    n=rng.normal(size=3); n/=np.linalg.norm(n); N=dot(n,A); ep_=I4+N; em_=(I4-N)@Ryz
    worst=max(worst,np.abs(N@ep_-ep_).max(),np.abs(N@em_+em_).max(),np.abs(flip(ep_)+em_).max(),np.abs(flip(em_)-ep_).max())
ok("E11b. the same carriers along any line n, e_+ = 1 + n.A, e_- = (1 - n.A) R_yz: n.A e_+- = +-e_+-, flip e_+ = -e_-, flip e_- = +e_+ on 20 random lines (%.0e)"%worst, worst<1e-13)
print("(F) light as the walker, along the normal of the own plane")
Fx=(I4+Ax)@Ay; E,B,_,_=parts(Fx); Ff=flip(Fx); Ef,Bf,sf,df=parts(Ff); _,_,sz,dz=parts(flip(Fz))
ok("F12. wave along x polarized along y, M = (1 + A_x) A_y: E = %s, B = %s. Flip term: E = %s, B = %s, s_t = %.0e, d_t = %.0e: light going down x (A_x M' = -M': %.0e), E a quarter-turn round in (y,z). The wave along z polarized along x: s_t = %.0f, d_t = %.0f (not light)"
   %(E,B,Ef,Bf,abs(sf),abs(df),np.abs(Ax@Ff+Ff).max(),sz,dz), abs(sf)+abs(df)<1e-15 and np.allclose(Ax@Ff,-Ff) and abs(E@Ef)<1e-15 and np.allclose(np.cross(Ef,Bf),-np.cross(E,B)) and abs(sz)+abs(dz)>0.5)
basis=[Ay,Az,Rzx,Rxy]
def comp4(Mx): cc=coords(Mx); return np.array([cc[6],cc[7],cc[2],cc[3]]),np.abs(np.delete(cc,[6,7,2,3])).max()
kx=1.1; G=np.zeros((4,4),complex); G0=np.zeros((4,4)); leak=0
for i,Bq in enumerate(basis):
    c1,l1=comp4(Ax@Bq); c2,l2=comp4(flip(Bq)); G[:,i]=-1j*kx*c1+a*c2; G0[:,i]=a*c2; leak=max(leak,l1,l2)
ok("F13. light along x with E, B in (y,z) stays so under IV.5b (12) (leak %.0e); generator squared = -(k^2 + a^2) (%.0e)"%(leak,np.abs(G@G+(kx**2+a**2)*np.eye(4)).max()), leak<1e-15 and np.abs(G@G+(kx**2+a**2)*np.eye(4)).max()<1e-13)
d=1e-6; t0=0.8; MB=lambda t: Rzx@expm(-a*t*Ryz); ME=lambda t: Ay@expm(a*t*Ryz)
rB=np.abs((MB(t0+d)-MB(t0-d))/(2*d)-a*flip(MB(t0))).max(); rE=np.abs((ME(t0+d)-ME(t0-d))/(2*d)-a*flip(ME(t0))).max()
EB_,BB_,sB,dB=parts(MB(t0)); EE_,BE_,sE,dE=parts(ME(t0)); cc=coords(MB(t0)@MB(t0).T); own=MB(t0)@Ryz@bar(MB(t0)); ownE=ME(t0)@Ryz@bar(ME(t0))
ok("F14. at rest: M = R_zx e^{-a t R_yz} solves (12) (%.0e): sums only (E part %.0e, s_t, d_t %.0e), the arrow s turned by %+.3f = -a t in (y,z); count/2 = %.0f, flow %.0e; M R_yz Mbar = -R_yz, constant (%.0e). M = A_y e^{+a t R_yz} solves it (%.0e): differences only, arrow turned by %+.3f = +a t; M R_yz Mbar = +R_yz (%.0e)"
   %(rB,np.abs(EB_).max(),abs(sB)+abs(dB),np.arctan2(BB_[2],BB_[1]),cc[0],np.abs(cc[5:8]).max(),np.abs(own+Ryz).max(),rE,np.arctan2(EE_[2],EE_[1]),np.abs(ownE-Ryz).max()),
   rB<1e-8 and rE<1e-8 and np.abs(EB_).max()<1e-15 and abs(np.arctan2(BB_[2],BB_[1])+a*t0)<1e-12 and abs(np.arctan2(EE_[2],EE_[1])-a*t0)<1e-12 and np.allclose(own,-Ryz) and np.allclose(ownE,Ryz))
c0=comp4(Fx)[0]; worst=0
for t in np.linspace(0,3,13):
    cq=expm(t*G0)@c0; Mq=cq[0]*Ay+cq[1]*Az+cq[2]*Rzx+cq[3]*Rxy; cf=coords(Mq@Mq.T); worst=max(worst,abs(cf[5]-cf[0]*np.cos(2*a*t)),abs(cf[6]),abs(cf[7]),abs(cf[0]-2))
ok("F15. the wave going up x at t = 0, uniform, flip on: count constant, flow along x = count x cos(2 a t), no flow sideways (%.0e)"%worst, worst<1e-12)
S0=-Ryz; r=[]
for et in (1.0,3.0):
    for q in (0,1):
        Lb=expm(et/2*A[q]); Sb=Lb@S0@bar(Lb); Eb_,Bb_,_,_=parts(Sb); r.append((np.linalg.norm(Eb_)/np.linalg.norm(Bb_),np.abs(Sb-S0).max()))
ok("F16. the own-plane product -R_yz of the walker at rest: run along x (rapidity 1, 3): unchanged (%.0e, %.0e); run along y: |E|/|B| = %.4f, %.4f = tanh(rapidity)"%(r[0][1],r[2][1],r[1][0],r[3][0]),
   r[0][1]<1e-13 and r[2][1]<1e-12 and abs(r[1][0]-np.tanh(1))<1e-12 and abs(r[3][0]-np.tanh(3))<1e-12)
def frame(u_):
    rr=u_@u_; jj=np.array([u_@Mk@u_ for Mk in A])/rr; ww=np.array([u_@Mk@T@u_ for Mk in A])/rr; return jj,ww,np.cross(jj,ww)
worst=0; spins=[]
for t in (0.0,0.4,1.1):
    Mt=MB(t); Xt=Ni@coords(Mt); ut,vt=Xt[:4],Xt[4:]; jj,ww,nq=frame(ut); spin=np.array([Xt@(J8@Rq/2)@Xt for Rq in R8])/(Xt@Xt/2); spins.append(spin)
    worst=max(worst,np.abs(vt-T@ut).max(),abs(jj[0]),np.abs(np.abs(nq)-[1,0,0]).max(),np.abs(spin-nq).max() if np.allclose(spin,nq) else np.abs(spin+nq).max(),np.abs(np.array([Xt@Mk@Xt for Mk in A8])).max())
j0_=frame((Ni@coords(MB(0.0)))[:4])[0]; j1_=frame((Ni@coords(MB(0.4)))[:4])[0]
ok("F17. that walker at rest in the counters: v = T u, total flow 0; the first set's flow is across x and turns by %.3f = 2 a t in (y,z) (t = 0.4); its kept arrow n and the spin vector X.(J R/2)X/(count/2) = %s are along the x axis (%.0e)"
   %(np.arccos(np.clip(j0_@j1_,-1,1)),np.round(spins[0],12),worst), worst<1e-12 and abs(np.arccos(np.clip(j0_@j1_,-1,1))-2*a*0.4)<1e-12)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
