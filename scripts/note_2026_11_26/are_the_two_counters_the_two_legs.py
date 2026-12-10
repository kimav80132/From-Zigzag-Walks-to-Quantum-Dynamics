"""are_the_two_counters_the_two_legs.py
Idea (26 Nov): the forward counter and the backward counter are the two legs of an event (out and back), both there at the same time.
What holds, and where it stops.  r = (u+, u-, v+, v-),  d_t r = G r,  G = -ck AA JJ + a TT on one wavelength."""
import numpy as np
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
I2=np.eye(2); T2=np.array([[0,1],[-1,0]],float); J2=np.array([[0,-1],[1,0]],float)
AA=np.kron(I2,np.diag([1.,-1.])); TT=np.kron(I2,T2); JJ=np.kron(J2,I2); I4=np.eye(4)
cross=lambda r: r[0]*r[3]-r[1]*r[2]            # forward of one pair x backward of the other, minus the other way: u+ v- - u- v+
count=lambda r: r@r
rng=np.random.default_rng(1); a,c=1.3,2.0
# 1 within ONE pair, at rest: forward x backward is not a weight
t=np.linspace(0,3,301); prod=np.cos(a*t)*(-np.sin(a*t))
check("1 one pair at rest, Q = (cos at, -sin at): Q+ Q- = -sin(2at)/2 changes sign, while Q+^2 + Q-^2 = 1", prod.min()<-0.4 and prod.max()>0.4)
# 2 the return walk is the same walk with the senses swapped: the coin R^T is A R A
th=0.37; R=np.cos(th)*I2+np.sin(th)*T2; A=np.diag([1.,-1.])
check("2 the coin of the walk run backward, R^T, is the same coin with the flip signs reversed: A R^T A = R", np.allclose(A@R.T@A,R))
# 3 the two rest classes: the second pair holds the first pair's amounts in the OPPOSITE counters
res=True
for sgn in (+1,-1):
    u=rng.normal(size=2); v=sgn*T2@u; r=np.r_[u,v]
    res&=np.allclose(TT@r,-sgn*JJ@r)
    res&=np.allclose([v[0],v[1]],[sgn*u[1],-sgn*u[0]])            # v+ = +-u-, v- = -+u+
    res&=np.isclose(cross(r),-sgn*(u@u)) and np.isclose(count(r),2*(u@u))
check("3 rest classes v = +-Tu: v+ = +-u-, v- = -+u+; then u+ v- - u- v+ = -+(u+^2 + u-^2) = -+ half the count: the square IS forward-of-one-pair times backward-of-the-other", res)
# 4 moving: on each half of a wavelength the cross product is (a/w) times half the count, with the sign of the half
res=True
for k in (0.0,0.4,1.1,3.0):
    G=-c*k*AA@JJ+a*TT; w=np.sqrt(c*c*k*k+a*a)
    for sgn in (+1,-1):
        P=0.5*(I4+sgn*JJ@G/w); r=P@rng.normal(size=4)
        res&=np.isclose(cross(r),-sgn*(a/w)*count(r)/2)
check("4 on a wavelength k, in the half Pi+-: u+ v- - u- v+ = -+(a/w) x half the count; equal to it only at rest (k = 0)", res)
# 5 and it is the same at all times in each half (an invariant of the turning)
from scipy.linalg import expm
k=0.9; G=-c*k*AA@JJ+a*TT; w=np.sqrt(c*c*k*k+a*a); r0=0.5*(I4+JJ@G/w)@rng.normal(size=4)
vals=[cross(expm(tt*G)@r0) for tt in np.linspace(0,5,40)]
check("5 in one half the cross product stays the same as the counters turn", np.allclose(vals,vals[0]))
# 6 a mixture of the two halves: the cross product is the difference of the two shares (it can vanish), the count is their sum
k=0.0; G=a*TT; rp=0.5*(I4+JJ@TT)@rng.normal(size=4); rm=0.5*(I4-JJ@TT)@rng.normal(size=4)
check("6 at rest, a mixture of the two classes: cross = -(share of one) + (share of the other), so it is not the count", np.isclose(cross(rp+rm),-count(rp)/2+count(rm)/2))
print("ALL PASS" if ok else "SOME FAILED")
