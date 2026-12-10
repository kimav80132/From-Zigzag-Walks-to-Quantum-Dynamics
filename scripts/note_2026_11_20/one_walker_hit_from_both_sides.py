"""Which "two" makes the two-sided object? (question of 21 Nov 2026.)  One walker, its frame M (IV.5b (D)), c = 1.
The walker's own bilinears are hit from both sides.  B1 = M R_yz Mbar (its own plane), B2 = M R_zx Mbar, B3 = M R_xy Mbar (the two planes across it).
 0. Mbar (the six plane turns reversed) reverses products: bar(M1 M2) = bar(M2) bar(M1); for a run or a turn S, bar(S) = S^-1
 1. each B is six numbers only (no s_t, d_t part), and a run or turn of the WALKER on one side, M -> S M, hits B on both sides: B -> S B S^-1
 2. walker at rest (sums only): B1 is a pure turn (B-like part only): the plane its clock turns in. Run it: an E-like part appears, E = -v x B type
 3. the walker's phase (its own turn, M -> M e^{theta R_yz}) leaves B1 alone and turns B2, B3 into each other by 2 theta
 4. no flip rate, one beam (a plane wave of one sign of rate): B2 is a plane wave of light: it obeys d_t s = -curl d, d_t d = curl s, div = 0,
    with twice the walker's wave vector, E and B across the motion, B^2 - E^2 = E.B = 0
 5. two beams in different directions in one walker: B2 no longer obeys those equations (the cross term has rate |k1| + |k2|, wave vector k1 + k2)
"""
import numpy as np
from scipy.linalg import expm
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
rng=np.random.default_rng(21)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); I4=np.eye(4); Z4=np.zeros((4,4)); A=[Ax,Ay,Az]; Ryz,Rzx,Rxy=Ay@Az,Az@Ax,Ax@Ay; om=Ax@Ay@Az
B8=[I4,Ryz,Rzx,Rxy,om,Ax,Ay,Az]; sgn=np.array([1,-1,-1,-1,1,-1,-1,-1])
Mof=lambda n: sum(n[i]*B8[i] for i in range(8)); coords=lambda M: np.array([np.trace(Bk.T@M)/4 for Bk in B8]); bar=lambda M: Mof(sgn*coords(M))
h=0.5
Nm=np.array([[h,0,0,0,0,0,-h,0],[0,0,h,0,h,0,0,0],[0,-h,0,0,0,0,0,h],[0,0,0,-h,0,-h,0,0],[0,0,0,-h,0,h,0,0],[0,h,0,0,0,0,0,h],[0,0,h,0,-h,0,0,0],[h,0,0,0,0,0,h,0]])
M1,M2=Mof(rng.normal(size=8)),Mof(rng.normal(size=8)); eta,th=0.7,0.9; e=rng.normal(size=3); e/=np.linalg.norm(e)
Srun=expm(eta/2*sum(e[k]*A[k] for k in range(3))); Sturn=expm(th/2*(e[0]*Ryz+e[1]*Rzx+e[2]*Rxy))
ok("0. bar(M1 M2) = bar(M2) bar(M1) (%.0e); bar(S) = S^-1 for a run (%.0e) and for a turn (%.0e)"
   %(np.abs(bar(M1@M2)-bar(M2)@bar(M1)).max(),np.abs(bar(Srun)@Srun-I4).max(),np.abs(bar(Sturn)@Sturn-I4).max()),
   np.abs(bar(M1@M2)-bar(M2)@bar(M1)).max()<1e-12 and np.abs(bar(Srun)@Srun-I4).max()<1e-12 and np.abs(bar(Sturn)@Sturn-I4).max()<1e-12)
Bil=lambda M,R: M@R@bar(M)
c1=[coords(Bil(M1,R)) for R in (Ryz,Rzx,Rxy)]; two=max(np.abs(Bil(S@M1,R)-S@Bil(M1,R)@np.linalg.inv(S)).max() for S in (Srun,Sturn) for R in (Ryz,Rzx,Rxy))
ok("1. B1, B2, B3 have no s_t, d_t part (%.0e); walker hit on one side, M -> S M, gives B -> S B S^-1 (%.0e)"%(max(max(abs(c[0]),abs(c[4])) for c in c1),two),
   max(max(abs(c[0]),abs(c[4])) for c in c1)<1e-12 and two<1e-12)
nrest=np.zeros(8); nrest[:4]=rng.normal(size=4); Mr=Mof(nrest); b=coords(Bil(Mr,Ryz)); vdir=np.array([1.,0,0]); Sb=expm(eta/2*Ax); bb=coords(Bil(Sb@Mr,Ryz))
Bv,Ev=b[1:4],b[5:8]; Bn,En=bb[1:4],bb[5:8]; v=np.tanh(eta); g=np.cosh(eta)
pred=[np.abs(En-s_*g*np.cross(v*vdir,Bv)).max() for s_ in (1,-1)]
ok("2. at rest B1 is a pure turn: E-like part %.0e, B-like part of size %.3f = the count over 2. Run at v = %.3f along x: an E-like part appears, E = -+ gamma v x B (%.0e), the part of B along the run is kept (%.0e)"
   %(np.abs(Ev).max(),np.linalg.norm(Bv),v,min(pred),abs(Bn[0]-Bv[0])), np.abs(Ev).max()<1e-13 and min(pred)<1e-12 and abs(Bn[0]-Bv[0])<1e-12)
al=0.4; Mp=M1@expm(al*Ryz); r1=np.abs(Bil(Mp,Ryz)-Bil(M1,Ryz)).max()
cands=[np.abs(Bil(Mp,Rzx)-(np.cos(2*al)*Bil(M1,Rzx)+q*np.sin(2*al)*Bil(M1,Rxy))).max() for q in (1,-1)]
ok("3. the walker's own turn by alpha: B1 unchanged (%.0e); B2 -> cos 2alpha B2 +- sin 2alpha B3 (%.0e)"%(r1,min(cands)), r1<1e-12 and min(cands)<1e-12)
# 4, 5: massless plane waves. X(x,t) = Re[ e^{i k.x} e^{tG(k)} z ], G = -i k.A8 ; one sign of rate: z an eigenvector with e^{-i|k|t}
blk=lambda Mx: np.block([[Mx,Z4],[Z4,Mx]]); A8=[blk(Mx) for Mx in A]
def beam(k):
    H=sum(k[j]*A8[j] for j in range(3)); w,V=np.linalg.eigh(H); a_=V[:,w>0]@rng.normal(size=4)       # moves along +k
    Jm=np.block([[Z4,-I4],[I4,Z4]]); return k,np.linalg.norm(k),a_+1j*(Jm@a_)                          # X = e^{-phi J} a: one sign of rate (the phase is the walker's own turn)
def Xfield(beams,x,t): return sum(np.real(np.exp(1j*(k@x-w*t))*z) for k,w,z in beams)
def six(beams,x,t,R=Rzx):
    c=coords(Bil(Mof(Nm@Xfield(beams,x,t)),R)); return c[1:4],c[5:8],c[0],c[4]
def maxwell_residual(beams,x,t,d=1e-4):
    f=lambda xx,tt: six(beams,xx,tt)
    ds=(f(x,t+d)[0]-f(x,t-d)[0])/(2*d); dd=(f(x,t+d)[1]-f(x,t-d)[1])/(2*d)
    g=lambda i,which: (f(x+d*np.eye(3)[i],t)[which]-f(x-d*np.eye(3)[i],t)[which])/(2*d)
    curl=lambda w_: np.array([g(1,w_)[2]-g(2,w_)[1],g(2,w_)[0]-g(0,w_)[2],g(0,w_)[1]-g(1,w_)[0]])
    div=lambda w_: g(0,w_)[0]+g(1,w_)[1]+g(2,w_)[2]
    s0,d0,_,_=f(x,t); size=np.linalg.norm(np.concatenate([ds,dd]))+1e-30
    return max(np.abs(ds+curl(1)).max(),np.abs(dd-curl(0)).max(),abs(div(0)),abs(div(1)))/size
b1=beam(np.array([0.3,-0.5,0.9])); x0=np.array([0.2,0.7,-0.4]); t0=0.6
s_,d_,st_,dt_=six([b1],x0,t0); kh=b1[0]/b1[1]
res1=maxwell_residual([b1],x0,t0)
# rate and wave vector of B2: compare B2(x + pi/(2|k|) khat) = -B2(x) (wave vector 2k)
s2,d2,_,_=six([b1],x0+np.pi/(2*b1[1])*kh,t0)
ok("4. one beam: B2 obeys d_t s = -curl d, d_t d = curl s, div = 0 (residual %.0e of its rate of change); E, B across the motion (%.0e, %.0e), B^2 - E^2 = %.0e, E.B = %.0e; a quarter of the walker's wavelength further on, B2 -> -B2 (%.0e): wave vector 2k"
   %(res1,abs(d_@kh),abs(s_@kh),s_@s_-d_@d_,s_@d_,max(np.abs(s2+s_).max(),np.abs(d2+d_).max())), res1<1e-5 and abs(d_@kh)<1e-12 and abs(s_@d_)<1e-12 and abs(s_@s_-d_@d_)<1e-12 and max(np.abs(s2+s_).max(),np.abs(d2+d_).max())<1e-10)
b2=beam(np.array([-0.8,0.4,0.2])); res2=maxwell_residual([b1,b2],x0,t0); b3=(1.7*b1[0],1.7*b1[1],beam(1.7*b1[0])[2]); res3=maxwell_residual([b1,b3],x0,t0)
ok("5. two beams in one walker: different directions: residual %.2f of the rate of change (not light); same direction, different wave numbers: residual %.0e (still light)"%(res2,res3), res2>0.05 and res3<1e-5)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
