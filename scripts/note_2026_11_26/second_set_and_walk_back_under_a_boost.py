"""second_set_and_walk_back_under_a_boost.py
Question (28 Nov 2026): why are the second set and the walk back the same only at rest? Is it that in motion the counters are
stretched differently, the backward ones the other way? Was that accounted for?
1+1: counters (Q+, Q-), boost S = diag(e^(eta/2), e^(-eta/2)) (III.15c), flip T = [[0,1],[-1,0]].
3+1: eight counters, boost S = exp(eta n.A / 2) on each set (IV.5b (B)), T of the draft's IV.4 (5).
At rest (one half, III.8c): second set v0 = T u0, walk back w0 = -T u0."""
import numpy as np
from scipy.linalg import expm
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
rng=np.random.default_rng(4)
# ---------- 1+1 ----------
T2=np.array([[0,1],[-1,0]],float); good=True
for _ in range(100):
    eta=rng.normal(); S=np.diag([np.exp(eta/2),np.exp(-eta/2)]); u0=rng.normal(size=2); v0=T2@u0; w0=-T2@u0
    u,v=S@u0,S@v0; w=-T2@u
    good&=np.allclose(w,np.linalg.inv(S)@w0) and np.allclose(v,-S@S@w) and np.allclose(v,[-np.exp(eta)*w[0],-np.exp(-eta)*w[1]])
    rho0=u0@u0+v0@v0; rho=u@u+v@v
    good&=np.isclose(u@T2@w+v@T2@(-T2@v),rho) and np.isclose(rho,np.cosh(eta)*rho0) and np.isclose(2*u@T2@v,2*u0@T2@v0) and np.isclose(abs(2*u0@T2@v0),rho0)
check("1 (1+1) a boost stretches the forward counter by e^(eta/2) and shrinks the backward one by e^(-eta/2). The second set is boosted WITH the walker, "
      "v = S v0. The walk back is boosted the OTHER way, w = -T u = S^-1 w0, because the flip exchanges the two counters. So v = -S S w: "
      "v+ = -e^(eta) w+, v- = -e^(-eta) w-, and they agree only at eta = 0",good)
check("2 (1+1) the two products are two counts of the same walker: walk out x walk back = cosh(eta) x (the count at rest), the count as the "
      "observer at rest makes it; the product of the two sets does not change with eta: the count in the walker's own frame",good)
# ---------- 3+1 ----------
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1.,-1.,1.]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); good3=True
for _ in range(100):
    n=rng.normal(size=3); n/=np.linalg.norm(n); eta=rng.normal(); nA=n[0]*Ax+n[1]*Ay+n[2]*Az
    S=np.cosh(eta/2)*np.eye(4)+np.sinh(eta/2)*nA; Si=np.cosh(eta/2)*np.eye(4)-np.sinh(eta/2)*nA
    u0=rng.normal(size=4); v0=T@u0; w0=-T@u0; u,v=S@u0,S@v0; w=-T@u
    good3&=np.allclose(w,Si@w0) and np.allclose(v,-S@S@w) and np.isclose(2*u@T@v,2*u0@T@v0)
    good3&=np.isclose(u@T@w,u@u)
    # the count: rho = cosh(eta) rho0 + sinh(eta) (flow at rest along n); zero flow at rest for v0 = T u0
    rho0=u0@u0+v0@v0; j0=u0@nA@u0+v0@nA@v0
    good3&=np.isclose(u@u+v@v,np.cosh(eta)*rho0+np.sinh(eta)*j0) and abs(j0)<1e-12
check("3 (3+1, any direction of motion) the same: w = S^-1 w0, v = -S S w with S = exp(eta n.A/2); walk out x walk back is the count u.u at every "
      "point; the count is cosh(eta) times the count at rest; the product of the two sets is the same in every frame",good3)
print("ALL PASS" if ok else "SOME FAILED")
