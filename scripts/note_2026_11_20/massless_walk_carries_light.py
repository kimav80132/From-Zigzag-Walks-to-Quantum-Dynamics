"""Does the 3+1 walk with no flip rate, started as a pure field (s = p = 0), work as a walk for light? (22 Nov 2026.)  c = 1, tick = 1 site.
The tick with a = 0 (IV.5c (9) without the coin): step along x, then y, then z; each step sends a counter one site up or down that axis,
(1/2)(1 + A) from behind plus (1/2)(1 - A) from ahead.  On a wave e^{ik.x} that is e^{-i k_z A_z} e^{-i k_y A_y} e^{-i k_x A_x}.
 1. one tick = a sum over 8 moves (one site up or down on each of the three axes), each with a matrix weight; the 8 weights add up to the identity;
    after n ticks: 8^n paths
 2. along the axis alone (k_x = k_y = 0) the tick is exact: each forward counter moves one site up, each backward one site down: ONE straight path
 3. a packet of light (E across k, B = k^ x E, s = p = 0) run on the lattice against Maxwell's own solution: error and the size of s, p,
    for four packets each twice as smooth as the one before, over the same time: both go to zero in proportion to the tick
 4. the weights are signed: the sum of the absolute values of the entries of one tick, per counter, is 4 (not 1): the same sign problem as with a flip rate
"""
import numpy as np
from scipy.linalg import expm
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
rng=np.random.default_rng(7)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); I4=np.eye(4); Z4=np.zeros((4,4)); blk=lambda M: np.block([[M,Z4],[Z4,M]]); A8=[blk(Ax),blk(Ay),blk(Az)]; E8=np.eye(8)
h=0.5
Nm=np.array([[h,0,0,0,0,0,-h,0],[0,0,h,0,h,0,0,0],[0,-h,0,0,0,0,0,h],[0,0,0,-h,0,-h,0,0],[0,0,0,-h,0,h,0,0],[0,h,0,0,0,0,0,h],[0,0,h,0,-h,0,0,0],[h,0,0,0,0,0,h,0]])
Ni=np.linalg.inv(Nm)                         # n = Nm X, n = (s, B_x, B_y, B_z | p, E_x, E_y, E_z)
P=[[(E8+A8[q])/2,(E8-A8[q])/2] for q in range(3)]                       # weights of "from behind" and "from ahead" on axis q
moves=[P[2][iz]@P[1][iy]@P[0][ix] for ix in (0,1) for iy in (0,1) for iz in (0,1)]
tot=sum(moves); absrow=sum(np.abs(m) for m in moves).sum(axis=1)
ok("1. one tick is 8 moves; their weights add up to the identity (%.0e); so n ticks are 8^n paths"%np.abs(tot-E8).max(), np.abs(tot-E8).max()<1e-15)
def U(k): return expm(-1j*k[2]*A8[2])@expm(-1j*k[1]*A8[1])@expm(-1j*k[0]*A8[0])
kz=0.7; Uz=U((0,0,kz)); d=np.diag(Uz); offd=np.abs(Uz-np.diag(d)).max()
ok("2. along the axis: the tick is diagonal (%.0e) with entries e^{-ik} on the four counters going up and e^{+ik} on the four going down: a pure shift by one site, one path"%offd,
   offd<1e-15 and np.allclose(np.sort(np.angle(d)),np.sort(np.concatenate([-kz*np.ones(4),kz*np.ones(4)]))))
def light(k,pol):                                                        # the eight numbers of a light wave going along k: s = p = 0, E across k, B = k^ x E
    kh=k/np.linalg.norm(k); e=pol-(pol@kh)*kh; e/=np.linalg.norm(e); b=np.cross(kh,e); n=np.zeros(8,complex); n[5:8]=e; n[1:4]=b; return n
def run(scale,T=4):
    k0=np.array([0.3,0.2,0.35])/scale; sig=0.06/scale; nt=T*scale; num=den=leak=0
    for _ in range(300):
        k=k0+sig*rng.normal(size=3); n0=light(k,rng.normal(size=3)); X=Ni@n0
        Xl=np.linalg.matrix_power(U(k),nt)@X; nl=Nm@Xl; nc=np.exp(-1j*np.linalg.norm(k)*nt)*n0          # lattice against Maxwell
        num+=np.sum(np.abs(nl-nc)**2); den+=np.sum(np.abs(nc)**2); leak+=abs(nl[0])**2+abs(nl[4])**2
    return np.sqrt(num/den),np.sqrt(leak/den)
res=[run(sc) for sc in (1,2,4,8)]
ok("3. a packet of light over the same time, each packet twice as smooth as the one before (tick halved): error against Maxwell %.4f, %.4f, %.4f, %.4f; size of s and p %.4f, %.4f, %.4f, %.4f (both halve each time)"
   %(res[0][0],res[1][0],res[2][0],res[3][0],res[0][1],res[1][1],res[2][1],res[3][1]), all(0.4<res[i+1][0]/res[i][0]<0.6 and 0.4<res[i+1][1]/res[i][1]<0.6 for i in range(3)))
ok("4. per counter, the absolute weights of one tick add up to %s (4, not 1): the paths are signed, as with a flip rate"%np.round(absrow,6), np.allclose(absrow,4))
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
