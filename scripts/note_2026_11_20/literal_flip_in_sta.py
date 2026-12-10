"""From the literal flip (time sense reversed at the rate a, III.1-III.5a) to the mass term of the Dirac-Hestenes equation (21 Nov 2026).
sigma_k = A_k, I = omega, gamma_0 psi gamma_0 = T psi T^-1 (sigma -> -sigma, I -> -I, space planes I sigma kept).  hbar = c = 1.
 1. the reflection of the time axis on what psi holds: 1 kept, the three planes holding time (sigma_k) reversed, the three planes of space
    (I sigma_k) kept, I reversed.  So it anticommutes with I (it is not I; it reverses the orientation, as any reflection of one axis does)
 2. carriers of the 1+1 walk along 3: e_+ = 1 + sigma_3 (going up 3), e_- = (gamma_0 e_+ gamma_0) I sigma_3 = (1 - sigma_3) I sigma_3
    (the time-reflected carrier, a quarter-turn round in the plane across 3).  sigma_3 e_+- = +- e_+-
 3. with psi = Q_+ e_+ + Q_- e_-, the equation (d_t + sigma_3 d_z) psi = -a (gamma_0 psi gamma_0) I sigma_3 is exactly III.5a (H):
    d_t Q_+ = -d_z Q_+ + a Q_-,  d_t Q_- = +d_z Q_- - a Q_+ ; the same two lines solved for d_z are III.5a (F), (d_z + eps d_t) Q_eps = a Q_-eps:
    the literal exchange, positive and symmetric, in the walk's own clock
 4. the reflection ALONE as the coupling, (d_t + sigma.grad) psi = a gamma_0 psi gamma_0: on e_+, (1 - sigma_3) it is the symmetric exchange in t,
    the telegraph (III.5, remark T); its square is +a^2: w^2 = k^2 - a^2
 5. on all eight numbers of psi: P = gamma_0 . gamma_0 has P^2 = +1, the flip F = -P . I sigma_3 has F^2 = -1; both anticommute with every sigma_k
    from the left, so (-sigma.k i + a P)^2 = -(k^2 - a^2) and (-sigma.k i + a F)^2 = -(k^2 + a^2)
"""
import numpy as np
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4)
s=[Ax,Ay,Az]; I=Ax@Ay@Az; Is=[I@M for M in s]; B8=[I4,Is[0],Is[1],Is[2],I,Ax,Ay,Az]; names=["1","I s1","I s2","I s3","I","s1","s2","s3"]
coords=lambda M: np.array([np.trace(Bk.T@M)/4 for Bk in B8]); g0=lambda M: T@M@np.linalg.inv(T)
P=lambda M: g0(M); F=lambda M: -g0(M)@Is[2]
sg=[int(round(coords(g0(Bk))[i])) for i,Bk in enumerate(B8)]
ok("1. gamma_0 . gamma_0 on (1, I s1, I s2, I s3, I, s1, s2, s3): signs %s; it anticommutes with I: P(I psi) = -I P(psi) (%.0e)"
   %(sg,max(np.abs(P(I@Bk)+I@P(Bk)).max() for Bk in B8)), sg==[1,1,1,1,-1,-1,-1,-1] and max(np.abs(P(I@Bk)+I@P(Bk)).max() for Bk in B8)<1e-15)
ep=I4+s[2]; em=g0(ep)@Is[2]
ok("2. e_+ = 1 + sigma_3, e_- = (gamma_0 e_+ gamma_0) I sigma_3 = (1 - sigma_3) I sigma_3 (%.0e); sigma_3 e_+ = e_+ (%.0e), sigma_3 e_- = -e_- (%.0e)"
   %(np.abs(em-(I4-s[2])@Is[2]).max(),np.abs(s[2]@ep-ep).max(),np.abs(s[2]@em+em).max()), np.allclose(em,(I4-s[2])@Is[2]) and np.allclose(s[2]@ep,ep) and np.allclose(s[2]@em,-em))
def comp2(M,basis):
    A_=np.array([b.reshape(16) for b in basis]).T; c,res,_,_=np.linalg.lstsq(A_,M.reshape(16),rcond=None); return c,np.abs(A_@c-M.reshape(16)).max()
cF=[comp2(F(b),[ep,em]) for b in (ep,em)]; Kt=np.array([cF[0][0],cF[1][0]]).T          # d_t Q = -diag(1,-1) d_z Q + a Kt Q
D=np.diag([1.,-1]); Kz=D@Kt                                                              # solved for d_z: d_z Q = -D d_t Q + a D Kt Q
ok("3. flip term on (e_+, e_-): closed (%.0e), matrix %s = III.5a (H)'s [[0,1],[-1,0]]; solved for d_z the exchange is %s = [[0,1],[1,0]]: (d_z + eps d_t) Q_eps = a Q_-eps, the literal positive exchange"
   %(max(cF[0][1],cF[1][1]),Kt.round(12).tolist(),Kz.round(12).tolist()), max(cF[0][1],cF[1][1])<1e-14 and np.allclose(Kt,[[0,1],[-1,0]]) and np.allclose(Kz,[[0,1],[1,0]]))
e2=I4-s[2]; cP=[comp2(P(b),[ep,e2]) for b in (ep,e2)]; Kp=np.array([cP[0][0],cP[1][0]]).T; k_,a_=1.1,0.7
Gp=-1j*k_*D+a_*Kp; Gf=-1j*k_*D+a_*Kt
ok("4. the reflection alone on (1 + sigma_3, 1 - sigma_3): matrix %s (symmetric exchange in t: the telegraph); square of its generator = -(k^2 - a^2) (%.0e); with the flip: -(k^2 + a^2) (%.0e)"
   %(Kp.round(12).tolist(),np.abs(Gp@Gp+(k_**2-a_**2)*np.eye(2)).max(),np.abs(Gf@Gf+(k_**2+a_**2)*np.eye(2)).max()),
   np.allclose(Kp,[[0,1],[1,0]]) and np.abs(Gp@Gp+(k_**2-a_**2)*np.eye(2)).max()<1e-14 and np.abs(Gf@Gf+(k_**2+a_**2)*np.eye(2)).max()<1e-14)
op=lambda f: np.array([coords(f(Bk)) for Bk in B8]).T                                    # 8x8 matrix of a linear map on psi
Pm,Fm=op(P),op(F); Lm=[op(lambda M,S=S: S@M) for S in s]; k=np.array([0.3,-0.8,0.5]); Sk=sum(k[i]*Lm[i] for i in range(3))
ok("5. on the eight numbers of psi: P^2 = +1 (%.0e), F^2 = -1 (%.0e); both anticommute with left sigma_k (%.0e); (-i sigma.k + aP)^2 = -(k^2 - a^2) (%.0e), (-i sigma.k + aF)^2 = -(k^2 + a^2) (%.0e)"
   %(np.abs(Pm@Pm-np.eye(8)).max(),np.abs(Fm@Fm+np.eye(8)).max(),max(np.abs(X@L+L@X).max() for X in (Pm,Fm) for L in Lm),
     np.abs((-1j*Sk+a_*Pm)@(-1j*Sk+a_*Pm)+(k@k-a_**2)*np.eye(8)).max(),np.abs((-1j*Sk+a_*Fm)@(-1j*Sk+a_*Fm)+(k@k+a_**2)*np.eye(8)).max()),
   np.allclose(Pm@Pm,np.eye(8)) and np.allclose(Fm@Fm,-np.eye(8)) and np.abs((-1j*Sk+a_*Fm)@(-1j*Sk+a_*Fm)+(k@k+a_**2)*np.eye(8)).max()<1e-13 and np.abs((-1j*Sk+a_*Pm)@(-1j*Sk+a_*Pm)+(k@k-a_**2)*np.eye(8)).max()<1e-13)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
