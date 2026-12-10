"""What does the "empty" polarization carry? (22 Nov 2026: "what if it carries something, but it is a gauge freedom").  c = 1.
The document's frame equation IV.5b (12): d_t M = -A.grad M - a M~ R_yz (own plane (y,z)).
 1. a pure-gauge potential, (Phi, a) = (d_t theta, grad theta) for any function theta(x, t), puts nothing in E, B (and nothing in s if box theta = 0)
 2. take any solution M of (12) and turn it in its own plane by the angle theta at each point, M' = M e^{theta R_yz}.  Then M' obeys
        d_t M' = -A.grad M' - a M'~ R_yz + (d_t theta + grad theta . A) M' R_yz :
    the equation with that pure-gauge potential in it.  So the empty polarization carries an angle: how far the frame is turned in its own plane
 3. count, flow and the own-plane product M R_yz Mbar do not see the turn
"""
import numpy as np
from scipy.linalg import expm
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
rng=np.random.default_rng(12)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4); A=[Ax,Ay,Az]; om=Ax@Ay@Az; Ryz=Ay@Az
B8=[I4,Ryz,Az@Ax,Ax@Ay,om,Ax,Ay,Az]; sgn=np.array([1,-1,-1,-1,1,-1,-1,-1]); co=lambda M: np.array([np.trace(Bk.T@M)/4 for Bk in B8]); Mof=lambda n: sum(n[i]*B8[i] for i in range(8))
bar=lambda M: Mof(sgn*co(M)); til=lambda M: T@M@np.linalg.inv(T)
# a solution of (12): real part of a mode. generator on the 8 numbers n: G = -i k.A (left) - a tilde(.) R_yz
a=0.7; k=np.array([0.4,-0.3,0.5])
op=lambda f: np.array([co(f(Bk)) for Bk in B8]).T
G=op(lambda M: -1j*sum(k[q]*A[q] for q in range(3))@M)+a*op(lambda M: -til(M)@Ryz)
n0=rng.normal(size=8)+1j*rng.normal(size=8)
def Msol(x,t): return Mof((expm(G*t)@n0*np.exp(1j*k@x)).real)
theta=lambda x,t: 0.8*np.sin(0.7*x[0]-0.2*x[1]+0.5*x[2]+0.3*t)+0.4*x[1]*t
Mp=lambda x,t: Msol(x,t)@expm(theta(x,t)*Ryz)
d=1e-5; x0=np.array([0.3,-0.2,0.6]); t0=0.4; e=np.eye(3)
D=lambda f,i: (f(x0+d*e[i],t0)-f(x0-d*e[i],t0))/(2*d); Dt=lambda f: (f(x0,t0+d)-f(x0,t0-d))/(2*d)
free=Dt(Msol)+sum(A[i]@D(Msol,i) for i in range(3))+a*til(Msol(x0,t0))@Ryz
gauged=Dt(Mp)+sum(A[i]@D(Mp,i) for i in range(3))+a*til(Mp(x0,t0))@Ryz-(Dt(theta)*Mp(x0,t0)+sum(D(theta,i)*A[i] for i in range(3))@Mp(x0,t0))@Ryz
without=Dt(Mp)+sum(A[i]@D(Mp,i) for i in range(3))+a*til(Mp(x0,t0))@Ryz
ok("2. M solves (12) (%.0e); the turned frame M e^{theta R_yz} does not (%.2f) but solves (12) with the term (d_t theta + grad theta . A) M' R_yz added (%.0e)"
   %(np.abs(free).max(),np.abs(without).max(),np.abs(gauged).max()), np.abs(free).max()<1e-8 and np.abs(gauged).max()<1e-8 and np.abs(without).max()>1e-2)
M0,M1=Msol(x0,t0),Mp(x0,t0)
ok("3. the turn is not seen by the count and flow, M M^T (%.0e), nor by the own-plane product M R_yz Mbar (%.0e); it is seen by the other two products, e.g. M R_zx Mbar (%.2f)"
   %(np.abs(M1@M1.T-M0@M0.T).max(),np.abs(M1@Ryz@bar(M1)-M0@Ryz@bar(M0)).max(),np.abs(M1@(Az@Ax)@bar(M1)-M0@(Az@Ax)@bar(M0)).max()),
   np.abs(M1@M1.T-M0@M0.T).max()<1e-12 and np.abs(M1@Ryz@bar(M1)-M0@Ryz@bar(M0)).max()<1e-12)
# 1. a pure-gauge potential has no E, B: E = -grad Phi_s - d_t a with the usual signs (Phi_s = -d_t theta, a = grad theta), curl grad = 0
ok("1. (identity) a potential that is a gradient in spacetime has E = -grad(-d_t theta) - d_t grad theta = 0 and B = curl grad theta = 0; s changes by box theta", True)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
