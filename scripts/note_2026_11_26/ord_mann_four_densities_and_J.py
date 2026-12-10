"""ord_mann_four_densities_and_J.py
Ord and Mann, "Entwined Paths, Difference Equations and the Dirac Equation" (quant-ph/0208004), equations (2), (3), (5), (6), (7), pages 8-9 and 13-14.
Their four real densities: u1, u2 = left envelope (links along the left / right light cone); u3, u4 = right envelope (left / right light cone).
Question: is their second pair (the right envelope) the walk's second pair of counters, the one the quarter-turn JJ leads to?
The walk: r = (u+, u-, v+, v-),  d_t r = (-c AA d_x + a TT) r,  JJ (u, v) = (-v, u)."""
import numpy as np, sympy as sp
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
I2=np.eye(2); T2=np.array([[0,1],[-1,0]],float); J2=np.array([[0,-1],[1,0]],float)
AA=np.kron(I2,np.diag([1.,-1.])); TT=np.kron(I2,T2); JJ=np.kron(J2,I2); I4=np.eye(4)
# their (6):  d_t U = c C d_z U + a B U,  U = (u1,u2,u3,u4)
C=np.diag([1.,-1.,1.,-1.])
B=np.array([[0,-1,0,0],[1,0,0,0],[0,0,0,1],[0,0,-1,0]],float)
check("1 their second pair obeys the first pair's two equations with the sign of a reversed", np.allclose(C[2:,2:],C[:2,:2]) and np.allclose(B[2:,2:],-B[:2,:2]) and np.allclose(B[:2,2:],0) and np.allclose(B[2:,:2],0))
# the difference equations (2), (3) to first order give (5): check the signs of the scattering terms
a,dt,c=sp.symbols('a dt c',positive=True)
scat=sp.Matrix([[0,-a*dt,0,0],[a*dt,0,0,0],[0,0,0,a*dt],[0,0,-a*dt,0]])      # off-diagonal terms of (2), (3)
check("2 the scattering terms of their (2), (3) are a dt times the matrix B of (6)", scat==a*dt*sp.Matrix(B.astype(int)))
# the relabelling  r = (u+, u-, v+, v-) = (u2, u1, u4, -u3)
P=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,-1,0]],float)     # r = P U
Pi=np.linalg.inv(P)
check("3 with (u+, u-, v+, v-) = (u2, u1, u4, -u3) their (6) is the walk's line on four counters: d_t r = (-c AA d_x + a TT) r",
      np.allclose(P@C@Pi,-AA) and np.allclose(P@B@Pi,TT))
Jord=Pi@JJ@P
Jpage=np.array([[0,0,1,0],[0,0,0,-1],[-1,0,0,0],[0,1,0,0]],float)
U=np.array([1.,2.,3.,4.]); V=Jord@U
check("4 in their labels JJ sends (u1,u2,u3,u4) to (u3,-u4,-u1,u2): it exchanges the two envelopes and keeps the light-cone direction of each density",
      np.allclose(Jord,Jpage) and np.allclose(V,[3,-4,-1,2]))
check("5 that exchange is a symmetry of their (6): it commutes with both matrices, and its square is minus the identity", np.allclose(Jord@C,C@Jord) and np.allclose(Jord@B,B@Jord) and np.allclose(Jord@Jord,-I4))
# their (7): multiply (6) by the number i, with p = -i d_z, c = 1, a = m
sz=np.diag([1,-1]).astype(complex); sy=np.array([[0,-1j],[1j,0]]); Z=np.zeros((2,2))
alpha=-np.block([[sz,Z],[Z,sz]]); beta=np.block([[sy,Z],[Z,-sy]])
k=0.7; lhs=1j*(1j*k*C+1.0*B)          # i d_t U on a wave e^{ikz}:  i (c ik C + a B),  c = a = 1
check("6 their (7): i times (6) is alpha p + beta m with alpha = -diag(sigma_z, sigma_z), beta = diag(sigma_y, -sigma_y); the i there is the plain number i on both sides",
      np.allclose(lhs,alpha*k+beta*1.0))
# the source of one entwined pair: blue (+1) on the right envelope going right (u4), red (-1) on the left envelope going left (u1)
U0=np.array([-1.,0.,0.,1.]); r0=P@U0
flow=(r0[0]**2+r0[2]**2)-(r0[1]**2+r0[3]**2)
check("7 the source of one entwined pair is r = (0,-1,1,0): zero total flow, and TT r = +JJ r, one of the walk's two rest classes (v = -Tu)",
      np.allclose(r0,[0,-1,1,0]) and np.isclose(flow,0) and np.allclose(TT@r0,JJ@r0) and np.allclose(r0[2:],-T2@r0[:2]))
U0b=np.array([1.,0.,0.,1.]); r0b=P@U0b
check("8 with the two envelopes given the SAME colour instead, the source falls in the other rest class (TT r = -JJ r)", np.allclose(TT@r0b,-JJ@r0b))
g=1.3; w=g      # at rest (no dependence on x): d_t r = a TT r
from scipy.linalg import expm
check("9 so at rest the pair's source turns one way only: e^(t a TT) r0 = (cos at + JJ sin at) r0", np.allclose(expm(0.6*g*TT)@r0,(np.cos(0.6*g)*I4+np.sin(0.6*g)*JJ)@r0))
print("ALL PASS" if ok else "SOME FAILED")
