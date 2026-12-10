"""The standard notation (STA / Pauli algebra) against the document's matrices, and "light as the walker" (21 Nov 2026).  c = hbar = 1.
Dictionary: sigma_k = A_k (4x4 real), I = omega = A_x A_y A_z, I sigma_k = R_k, even multivector psi = the frame M,
            reverse psi~ = bar(M), gamma_0 psi gamma_0 = T M T^-1 (sigma -> -sigma, I -> -I).
 1. the matrices obey the Pauli algebra: sigma_i sigma_j = delta_ij + eps_ijk I sigma_k, I central, I^2 = -1; sigma_2 sigma_1 = -I sigma_3
 2. step 1: L2 L1 = c c + sigma_1 s c + sigma_2 s c + sigma_2 sigma_1 s s = L R, R = e^{-I sigma_3 theta/2}, tan(theta/2) = tanh(a/2) tanh(b/2)
 3. steps 2, 4: light along 3, F = (1 + sigma_3) sigma_1 = sigma_1 + I sigma_2: I sigma_3 F = I F (the plane across the motion acts as I);
    R F R~ = e^{-I theta} F = E turned by theta in that plane, beam direction kept
 4. the flip term of the Dirac-Hestenes equation, (d_t + sigma.grad) psi = -a (gamma_0 psi gamma_0) I sigma_3, on light:
    gamma_0 F gamma_0 = -E + I B (beam reversed); for a beam along 3 the result is again a pure bivector, beam down 3, E a quarter-turn round;
    for a beam along 1 it is not a pure bivector (scalar and pseudoscalar parts appear)
 5. so transverse light along 3 is closed under the equation: on (E_x, E_y, B_x, B_y) e^{ikz} the generator squares to -(k^2 + a^2)
 6. at rest: psi(t) = I b e^{-I sigma_3 a t} (b in the plane across 3) is a solution: a B-type arrow turning in that plane at the rate a; count 1,
    flow 0, spin bivector psi I sigma_3 psi~ = -I sigma_3, constant.  The E-type arrow, sigma_1 e^{+I sigma_3 a t}, is a solution turning the other way
 7. a light beam up 3 put in at t = 0, F = sigma_1 + I sigma_2: E and B turn opposite ways; flow along 3 = count x cos(2 a t): up, down, up ...
 8. the spin bivector is field-like (hit on both sides): run along 3 leaves -I sigma_3 unchanged; run along 1 gives it an E-type part, |E|/|B| = tanh(rapidity)
"""
import numpy as np
from scipy.linalg import expm
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4)
s=[Ax,Ay,Az]; I=Ax@Ay@Az; Is=[I@M for M in s]
B8=[I4,Is[0],Is[1],Is[2],I,Ax,Ay,Az]; sgn=np.array([1,-1,-1,-1,1,-1,-1,-1])
Mof=lambda n: sum(n[i]*B8[i] for i in range(8)); coords=lambda M: np.array([np.trace(Bk.T@M)/4 for Bk in B8])
rev=lambda M: Mof(sgn*coords(M)); g0=lambda M: T@M@np.linalg.inv(T); dag=lambda M: g0(rev(M))          # reverse; gamma_0 . gamma_0; Pauli reverse
EB=lambda M: (coords(M)[5:8],coords(M)[1:4],coords(M)[0],coords(M)[4])                                 # E (sigma part), B (I sigma part), scalar, pseudoscalar
eps=np.zeros((3,3,3)); eps[0,1,2]=eps[1,2,0]=eps[2,0,1]=1; eps[0,2,1]=eps[2,1,0]=eps[1,0,2]=-1
e1=max(np.abs(s[i]@s[j]-((i==j)*I4+sum(eps[i,j,k]*Is[k] for k in range(3)))).max() for i in range(3) for j in range(3))
ok("1. Pauli algebra: sigma_i sigma_j = delta_ij + eps_ijk I sigma_k (%.0e); I commutes with the sigmas (%.0e), I^2 = -1 (%.0e); sigma_2 sigma_1 = -I sigma_3 (%.0e); gamma_0 . gamma_0 reverses sigma and I (%.0e)"
   %(e1,max(np.abs(I@M-M@I).max() for M in s),np.abs(I@I+I4).max(),np.abs(s[1]@s[0]+Is[2]).max(),max(max(np.abs(g0(M)+M).max() for M in s),np.abs(g0(I)+I).max())),
   e1<1e-15 and np.allclose(I@I,-I4) and np.allclose(s[1]@s[0],-Is[2]) and np.allclose(g0(I),-I))
a,b=0.9,0.6; L1,L2=expm(a/2*s[0]),expm(b/2*s[1]); ca,sa,cb,sb=np.cosh(a/2),np.sinh(a/2),np.cosh(b/2),np.sinh(b/2)
th=2*np.arctan(np.tanh(a/2)*np.tanh(b/2)); R=expm(-th/2*Is[2]); L=L2@L1@rev(R); cL=coords(L)
ok("2. L2 L1 = c c + sigma_1 s c + sigma_2 s c + sigma_2 sigma_1 s s (%.0e); with tan(theta/2) = tanh(a/2) tanh(b/2), theta = %.4f: L2 L1 R~ is a pure boost (rotation and I parts %.0e); theta ~ ab/2 = %.4f"
   %(np.abs(L2@L1-(cb*ca*I4+sa*cb*s[0]+sb*ca*s[1]+sa*sb*s[1]@s[0])).max(),th,np.abs(cL[1:5]).max(),a*b/2), np.abs(L2@L1-(cb*ca*I4+sa*cb*s[0]+sb*ca*s[1]+sa*sb*s[1]@s[0])).max()<1e-13 and np.abs(cL[1:5]).max()<1e-13)
F=(I4+s[2])@s[0]; E,B,_,_=EB(F); F2=R@F@rev(R); E2,B2,_,_=EB(F2)
ok("3. F = (1 + sigma_3) sigma_1: E = %s, B = %s; I sigma_3 F = I F (%.0e); R F R~ = e^{-I theta} F (%.0e): E turned by %.4f = theta in the plane across 3, E x B still along +3 (%.0e)"
   %(E,B,np.abs(Is[2]@F-I@F).max(),np.abs(F2-expm(-th*I)@F).max(),np.arctan2(E2[1],E2[0]),np.abs(np.cross(E2,B2)-[0,0,1]).max()),
   np.allclose(Is[2]@F,I@F) and np.allclose(F2,expm(-th*I)@F) and abs(np.arctan2(E2[1],E2[0])-th)<1e-12 and np.allclose(np.cross(E2,B2),[0,0,1]))
flip=lambda M: -g0(M)@Is[2]
Em,Bm,_,_=EB(g0(F)); Ff=flip(F); Ef,Bf,sc,ps=EB(Ff); Fx=(I4+s[0])@s[1]; _,_,scx,psx=EB(flip(Fx))
ok("4. gamma_0 F gamma_0: E -> %s, B -> %s (E reversed, B kept: beam reversed). Flip term on the beam along 3: E = %s, B = %s, scalar %.0e, pseudoscalar %.0e: light again, going down 3 (sigma_3 F' = -F': %.0e), E a quarter-turn round. On a beam along 1: scalar %.0f, pseudoscalar %.0f (not a pure bivector)"
   %(Em,Bm,Ef,Bf,abs(sc),abs(ps),np.abs(s[2]@Ff+Ff).max(),scx,psx), np.allclose(Em,-E) and np.allclose(Bm,B) and abs(sc)+abs(ps)<1e-15 and np.allclose(s[2]@Ff,-Ff) and abs(E@Ef)<1e-15 and abs(scx)+abs(psx)>0.5)
# 5. generator on transverse bivectors along 3, mode e^{ikz}: d_t psi = -ik sigma_3 psi + a flip(psi)
basis=[s[0],s[1],Is[0],Is[1]]; k_,a_=1.1,0.7
def comp(M): c=coords(M); return np.array([c[5],c[6],c[1],c[2]]),np.abs(np.delete(c,[5,6,1,2])).max()
G=np.zeros((4,4),complex); leak=0
for i,Bm_ in enumerate(basis):
    c1,l1=comp(s[2]@Bm_); c2,l2=comp(flip(Bm_)); G[:,i]=-1j*k_*c1+a_*c2; leak=max(leak,l1,l2)
ok("5. transverse light along 3 stays transverse light under the equation (leak %.0e); its generator squares to -(k^2 + a^2) (%.0e): w^2 = k^2 + a^2"%(leak,np.abs(G@G+(k_**2+a_**2)*np.eye(4)).max()), leak<1e-15 and np.abs(G@G+(k_**2+a_**2)*np.eye(4)).max()<1e-13)
# 6. rest solutions
d=1e-6; psiB=lambda t: Is[0]@expm(-a_*t*Is[2]); psiE=lambda t: s[0]@expm(+a_*t*Is[2]); t0=0.8
rB=np.abs((psiB(t0+d)-psiB(t0-d))/(2*d)-a_*flip(psiB(t0))).max(); rE=np.abs((psiE(t0+d)-psiE(t0-d))/(2*d)-a_*flip(psiE(t0))).max()
EBt=EB(psiB(t0)); cf=coords(psiB(t0)@dag(psiB(t0))); S=psiB(t0)@Is[2]@rev(psiB(t0)); angB=np.arctan2(EBt[1][1],EBt[1][0]); angE=np.arctan2(EB(psiE(t0))[0][1],EB(psiE(t0))[0][0])
ok("6. psi = I sigma_1 e^{-I sigma_3 a t} solves d_t psi = -a (gamma_0 psi gamma_0) I sigma_3 (%.0e): pure B-type (E part %.0e), arrow turned by %+.3f = -a t; count %.0f, flow %.0e; spin bivector psi I sigma_3 psi~ = -I sigma_3 (%.0e). psi = sigma_1 e^{+I sigma_3 a t} also solves it (%.0e): E-type arrow turned by %+.3f = +a t"
   %(rB,np.abs(EBt[0]).max(),angB,cf[0],np.abs(cf[5:8]).max(),np.abs(S+Is[2]).max(),rE,angE),
   rB<1e-8 and rE<1e-8 and np.abs(EBt[0]).max()<1e-15 and abs(angB+a_*t0)<1e-12 and abs(angE-a_*t0)<1e-12 and np.allclose(S,-Is[2]) and abs(cf[0]-1)<1e-14 and np.abs(cf[5:8]).max()<1e-14)
# 7. a beam put in at t = 0, uniform: psi(t) = e^{t a flip} psi(0) (flip is linear; use the 4x4 transverse generator with k = 0)
G0=np.zeros((4,4))
for i,Bm_ in enumerate(basis): G0[:,i]=a_*comp(flip(Bm_))[0]
c0=comp(F)[0]; worst=0
for t in np.linspace(0,3,13):
    c=expm(t*G0)@c0; psi=c[0]*s[0]+c[1]*s[1]+c[2]*Is[0]+c[3]*Is[1]; cf=coords(psi@dag(psi)); worst=max(worst,abs(cf[7]-cf[0]*np.cos(2*a_*t)),abs(cf[5]),abs(cf[6]),abs(cf[0]-2))
ok("7. a light beam up 3 at t = 0 with the flip on: count constant, flow along 3 = count x cos(2 a t) (%.0e): up, down, up, at the rate 2a; no flow sideways"%worst, worst<1e-12)
S0=-Is[2]; r=[]
for eta in (1.0,3.0):
    for k in (2,0):
        Lb=expm(eta/2*s[k]); Sb=Lb@S0@rev(Lb); Eb,Bb,_,_=EB(Sb); r.append((np.linalg.norm(Eb)/np.linalg.norm(Bb),np.abs(Sb-S0).max()))
ok("8. spin bivector -I sigma_3, walker run along 3 (rapidity 1, 3): unchanged (%.0e, %.0e); run along 1: |E|/|B| = %.4f, %.4f = tanh(rapidity) (%.4f, %.4f)"
   %(r[0][1],r[2][1],r[1][0],r[3][0],np.tanh(1),np.tanh(3)), r[0][1]<1e-13 and r[2][1]<1e-12 and abs(r[1][0]-np.tanh(1))<1e-12 and abs(r[3][0]-np.tanh(3))<1e-12)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
