"""way_back_on_eight_counters.py
The 1+1 results of 26 Nov (retraced leg, own strand, X and N, the limit a -> 0), redone on the eight counters of three space dimensions.
Matrices: the draft's IV.4 (5) (real, Majorana's): A_x, A_y, A_z symmetric, T antisymmetric.
r = (u, v), u and v real columns of four; JJ (u, v) = (-v, u); on a wave vector k = k n:  G = -ck (n.A) JJ + a T,  w^2 = c^2k^2 + a^2."""
import numpy as np, itertools
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1.,-1.,1.]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); A=[Ax,Ay,Az]; I4=np.eye(4)
I2=np.eye(2); J2=np.array([[0,-1],[1,0]],float); big=lambda M: np.kron(I2,M); JJ=np.kron(J2,I4); I8=np.eye(8)
rel=all(np.allclose(M,M.T) and np.allclose(M@M,I4) and np.allclose(M@T+T@M,0) for M in A) and np.allclose(T,-T.T) and np.allclose(T@T,-I4) \
    and all(np.allclose(A[i]@A[j]+A[j]@A[i],0) for i in range(3) for j in range(i))
check("1 the draft's four matrices: three symmetric with square 1, the flip antisymmetric with square -1, all four anticommute", rel)
rng=np.random.default_rng(5); c=1.0
def setup(a,k,n):
    nA=sum(ni*Ai for ni,Ai in zip(n,A)); G=-c*k*big(nA)@JJ+a*big(T); w=np.sqrt(c*c*k*k+a*a); return nA,G,w
n=np.array([0.3,-0.5,0.8]); n/=np.linalg.norm(n)
nA,G,w=setup(1.3,0.9,n)
check("2 G G = -(c^2k^2 + a^2); J G is symmetric with square +w^2: the two halves exist as in one dimension", np.allclose(G@G,-w*w*I8) and np.allclose(JJ@G,(JJ@G).T) and np.allclose(JJ@G@JJ@G,w*w*I8))
from scipy.linalg import expm
res=True; resN=True; resR=True
for a,k in ((1.3,0.0),(1.3,0.9),(0.4,2.5)):
    nA,G,w=setup(a,k,n); eta=np.arcsinh(c*k/a)
    for sgn in (+1,-1):
        r=0.5*(I8+sgn*JJ@G/w)@rng.normal(size=8); u,v=r[:4],r[4:]
        res&=np.allclose(v,sgn*T@expm(-sgn*eta*nA)@u)                      # the own strand
        Xc=2*abs(u@T@v); Nc=r@r
        resN&=np.isclose(Nc,np.cosh(eta)*Xc) and np.isclose(Xc/a,Nc/w)
        W=-T@u; W2=-T@v
        resR&=np.isclose(u@T@W+v@T@W2,Nc) and (k>0 or np.allclose(v,-sgn*W))
check("3 in a half, the own strand is v = +-T e^(-+eta n.A) u: the first set, senses swapped along n, with the boost on it", res)
check("4 N = cosh(eta) X and X/a = N/w, with X = 2|u.T v|, for any direction n", resN)
check("5 the retraced leg W = -T u gives u.T W = u.u per set, in total N; it equals the own strand only at rest", resR)
# 6 how many products of one set with the other do not depend on where the turn JJ is started
anti=[T,Ax@Ay,Ay@Az,Az@Ax,Ax@Ay@Az,T@Ax@Ay@Az]
indep=np.linalg.matrix_rank(np.array([M.flatten() for M in anti]))==6 and all(np.allclose(M,-M.T) for M in anti)
u,v=rng.normal(size=4),rng.normal(size=4); th=0.77; u2,v2=np.cos(th)*u-np.sin(th)*v,np.sin(th)*u+np.cos(th)*v
inv=all(np.isclose(u@M@v,u2@M@v2) for M in anti); S=Ax; notinv=not np.isclose(u@S@v,u2@S@v2)
check("6 in three dimensions SIX such products exist (one in one dimension): u.M v with M = T, A_xA_y, A_yA_z, A_zA_x, A_xA_yA_z, T A_xA_yA_z", indep and inv and notinv)
# 7 what the three with A_iA_j are: the spin of the usual theory (psi = u + i v, Sigma_k = -i A_i A_j)
psi=u+1j*v; ok7=True
for (i,j) in ((1,2),(2,0),(0,1)):
    Sig=-1j*A[i]@A[j]; ok7&=np.allclose(Sig,Sig.conj().T) and np.isclose((psi.conj()@Sig@psi).real,2*u@(A[i]@A[j])@v)
check("7 the three with A_iA_j are the spin density: psi* Sigma_k psi = 2 u.(A_iA_j) v, so the axis is made by the two strands together", ok7)
# 8 the flip rate taken to zero, wave along n
res=True
for a in (1e-3,1e-6):
    nA,G,w=setup(a,0.8,n); r=0.5*(I8+JJ@G/w)@rng.normal(size=8); u,v=r[:4],r[4:]
    Pb=0.5*(I4-nA)                                # the counters that go backward along n
    res&=np.linalg.norm(Pb@u)<5*a and np.linalg.norm(Pb@v)<5*a
    res&=np.isclose(2*abs(u@T@v)/a,(r@r)/w)
    pot=-(Pb@v)/a; res&=np.linalg.norm(pot)>1e-3 and np.linalg.norm(pot)<10
nA,G,w=setup(0.0,0.8,n); r0=0.5*(I8+JJ@G/w)@rng.normal(size=8)
res&=np.allclose(0.5*(I4-nA)@r0[:4],0) and np.isclose(abs(r0[:4]@T@r0[4:]),0)
check("8 a -> 0: the counters that go backward along n read zero, X -> 0, the potential -(backward)/a stays finite, and X/a -> N/(ck)", res)
print("ALL PASS" if ok else "SOME FAILED")
