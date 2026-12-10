"""How the two column lines of IV.5a (12) are the Dirac equation.  c = 1; a derivative d_k on a pattern e^{i k.x} is a number.
   d_t f = -(Ax dx + Ay dy + Az dz) f + a Az b,      d_t b = -(Ax dx + Ay dy - Az dz) b - a Az f.
 1. turn the backward row, bt = Az b:   d_t f = -(A.grad) f + a bt,   d_t bt = +(A.grad) bt - a f      (every entry compared)
 2. on the eight, Y = (f | b):  J d_t Y = [ sum_k A8_k (-J d_k) + a (J T8) ] Y ; with J read as i this is
    i d_t Psi = [ alpha . p + beta m ] Psi  with alpha_k = A8_k, beta = J T8, p = -i grad, m = a.
    Dirac's conditions: alpha_k^2 = 1, beta^2 = 1, the four anticommute; and J^2 = -1, J commutes with all four.
 3. each row as two complex numbers: phi = (f_0 + i f_xy, f_x - i f_y), chi = (b_0 + i b_xy, b_x - i b_y), i = J.
    On phi the three direction matrices are (sigma_x, -sigma_y, sigma_z); on chi (sigma_x, -sigma_y, -sigma_z); the flip is +a sigma_z chi, -a sigma_z phi.
 4. the textbook two-block form: psi_R = phi, psi_L = i sigma_z chi, s = (sigma_x, -sigma_y, sigma_z):
    i d_t psi_R = -i s.grad psi_R + a psi_L,    i d_t psi_L = +i s.grad psi_L + a psi_R ;
    s_j s_k + s_k s_j = 2 delta_jk (the three s are the Pauli matrices up to a mirror: s_x s_y s_z = -i)
 5. a boost along z: on the column f it is C + S Az, on the column b it is C - S Az: every counter that goes up z is multiplied by
    e^{eta/2}, every counter that goes down z by e^{-eta/2}; f_0 grows and b_0 shrinks.  The lines keep their form
    (the boost B = exp(eta A8_z / 2) obeys  B (d_t + A8.grad - a T8) B = (boosted derivatives) ... checked as: B^T-free identity below)
"""
import numpy as np
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); Z=np.zeros((4,4)); I4=np.eye(4); I8=np.eye(8)
A8=[np.block([[Ax,Z],[Z,Ax]]),np.block([[Ay,Z],[Z,Ay]]),np.block([[Az,Z],[Z,-Az]])]; T8=np.block([[Z,Az],[-Az,Z]])
om=Ax@Ay@Az; J=np.block([[-om,Z],[Z,-om]])
ok=True
def say(n,c,m):
    global ok; ok&=bool(c); print(("PASS " if c else "FAIL ")+str(n)+" "+m)
rng=np.random.default_rng(7); k=rng.normal(size=3); a=0.8; ik=1j*k
# the lines as given: generator L with d_t Y = L Y
Lf_f=-(ik[0]*Ax+ik[1]*Ay+ik[2]*Az); Lf_b=a*Az; Lb_b=-(ik[0]*Ax+ik[1]*Ay-ik[2]*Az); Lb_f=-a*Az
L=np.block([[Lf_f,Lf_b],[Lb_f,Lb_b]])
say(0,np.allclose(L,-sum(ik[j]*A8[j] for j in range(3))+a*T8),"the two column lines are d_t Y = [-A8.grad + a T8] Y")
# 1
W=np.block([[I4,Z],[Z,Az]]); L1=W@L@np.linalg.inv(W); Ag=ik[0]*Ax+ik[1]*Ay+ik[2]*Az
say(1,np.allclose(L1,np.block([[-Ag,a*I4],[-a*I4,Ag]])),"with bt = Az b:  d_t f = -(A.grad) f + a bt,  d_t bt = +(A.grad) bt - a f")
# 2
beta=J@T8
c=all(np.allclose(M@M,I8) for M in A8+[beta]) and all(np.allclose(M@N+N@M,0) for i_,M in enumerate(A8+[beta]) for j_,N in enumerate(A8+[beta]) if i_<j_)
c&=np.allclose(J@J,-I8) and all(np.allclose(J@M,M@J) for M in A8+[beta,T8])
c&=np.allclose(J@L,sum(A8[j]@(-J*ik[j]) for j in range(3))+a*beta)     # J d_t = sum A8_k (-J d_k) + a J T8
say(2,c,"alpha_k = A8_k, beta = J T8: squares 1, the four anticommute; J^2 = -1 and J commutes with them; J d_t Y = [alpha.(-J grad) + a beta] Y")
# 3 complex coordinates: phi1 = f0 + i fxy, phi2 = fx - i fy, chi1 = b0 + i bxy, chi2 = bx - i by
Cm=np.zeros((4,8),complex); Cm[0,0]=1; Cm[0,3]=1j; Cm[1,1]=1; Cm[1,2]=-1j; Cm[2,4]=1; Cm[2,7]=1j; Cm[3,5]=1; Cm[3,6]=-1j
sx=np.array([[0,1],[1,0]],complex); sy=np.array([[0,-1j],[1j,0]]); sz=np.diag([1.,-1]).astype(complex); O2=np.zeros((2,2)); I2=np.eye(2)
c=np.allclose(Cm@J,1j*Cm)                                             # J is multiplication by i
bl=lambda P,Q: np.block([[P,O2],[O2,Q]])
c&=np.allclose(Cm@A8[0],bl(sx,sx)@Cm) and np.allclose(Cm@A8[1],bl(-sy,-sy)@Cm) and np.allclose(Cm@A8[2],bl(sz,-sz)@Cm)
c&=np.allclose(Cm@T8,np.block([[O2,sz],[-sz,O2]])@Cm)
say(3,c,"phi = (f_0+i f_xy, f_x-i f_y), chi = (b_0+i b_xy, b_x-i b_y): J is i; directions (sx,-sy,sz) on phi, (sx,-sy,-sz) on chi; flip +a sz chi, -a sz phi")
# 4 textbook two-block form
s=[sx,-sy,sz]; V=np.block([[I2,O2],[O2,1j*sz]])                         # Psi = (phi, i sz chi)
Lc=-(ik[0]*bl(sx,sx)+ik[1]*bl(-sy,-sy)+ik[2]*bl(sz,-sz))+a*np.block([[O2,sz],[-sz,O2]])      # d_t (phi,chi) = Lc (phi,chi)
Lp=V@Lc@np.linalg.inv(V); sg=sum(ik[j]*s[j] for j in range(3))
H=1j*Lp                                                                 # i d_t Psi = H Psi
c=np.allclose(H,np.block([[-1j*sg,a*I2],[a*I2,1j*sg]]))
alpha=[bl(s[j],-s[j]) for j in range(3)]; betac=np.block([[O2,I2],[I2,O2]])
c&=np.allclose(H,sum(alpha[j]*k[j] for j in range(3))+a*betac)          # H = alpha.p + beta m with p = k (p = -i grad on e^{ikx})
c&=all(np.allclose(s[i_]@s[j_]+s[j_]@s[i_],2*(i_==j_)*I2) for i_ in range(3) for j_ in range(3)) and np.allclose(s[0]@s[1]@s[2],-1j*I2)
c&=np.allclose(H@H,(k@k+a*a)*np.eye(4))
say(4,c,"psi_R = phi, psi_L = i sz chi:  i d_t psi_R = -i s.grad psi_R + a psi_L,  i d_t psi_L = +i s.grad psi_L + a psi_R;  H = alpha.p + beta m,  H^2 = p^2 + m^2")
# 5 boost along z
eta=0.9; C,S=np.cosh(eta/2),np.sinh(eta/2); B=C*I8+S*A8[2]
d=np.diag(B); up=[0,3,5,6]; dn=[1,2,4,7]
c=np.allclose(B[:4,:4],C*I4+S*Az) and np.allclose(B[4:,4:],C*I4-S*Az) and np.allclose(d[up],np.exp(eta/2)) and np.allclose(d[dn],np.exp(-eta/2)) and np.allclose(B-np.diag(d),0)
# covariance: if Y solves the lines with (w, k), then B Y solves them with the boosted (w', k'):  [ -i w' + i k'.A8 - a T8 ] B = B^{-1} [ -i w + i k.A8 - a T8 ]  (same form, boosted numbers)
w=rng.normal(); ch,sh=np.cosh(eta),np.sinh(eta); wp=ch*w+sh*k[2]; kp=np.array([k[0],k[1],ch*k[2]+sh*w])
D=lambda w_,k_: -1j*w_*I8+1j*sum(k_[j]*A8[j] for j in range(3))-a*T8
c5=np.allclose(D(wp,kp)@B,np.linalg.inv(B)@D(w,k))
say(5,c and c5,"boost along z: C + S Az on f, C - S Az on b; counters going up z (f_0, f_xy, b_x, b_y) times e^{eta/2}, those going down (f_x, f_y, b_0, b_xy) times e^{-eta/2}; the lines keep their form")
print("ALL PASS" if ok else "SOME FAIL")
