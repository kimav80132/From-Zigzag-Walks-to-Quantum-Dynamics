"""turning_around_with_three_boosts.py  (8 Dec 2026)
A stretch going up z at c, forward in time.  Three boosts: along x, along z, back along x.  Result: the same stretch going down z.
(a) the stretch itself, as a light-like arrow (E; p_x, p_z) with E > 0 = forward in time;  (b) the two counters (q_0, q_x)."""
import sympy as sp
eta=sp.asinh(1); ok=[]
def P(flag,msg): ok.append(bool(flag)); print(("PASS " if flag else "FAIL ")+msg)
def Lx(h): return sp.Matrix([[sp.cosh(h),sp.sinh(h),0],[sp.sinh(h),sp.cosh(h),0],[0,0,1]])          # pushes the stretch along +x
def Lz(h): return sp.Matrix([[sp.cosh(h),0,-sp.sinh(h)],[0,1,0],[-sp.sinh(h),0,sp.cosh(h)]])        # a runner along +z
zeta=sp.log(sp.coth(eta/2)**2)
k0=sp.Matrix([1,0,1]); k1=Lx(eta)*k0; k2=Lz(zeta)*k1; k3=Lx(-eta)*k2
show=lambda k:[sp.N(w,5) for w in k]; vel=lambda k:(sp.N(k[1]/k[0],4),sp.N(k[2]/k[0],4))
for name,k in [("start",k0),("after the boost along x",k1),("after the runner along z",k2),("after the boost back along x",k3)]:
    print("     %-30s (E; p_x, p_z) = %s   velocity/c (x, z) = %s"%(name,show(k),vel(k)))
P(all(sp.simplify(k[0]**2-k[1]**2-k[2]**2)==0 and sp.N(k[0])>0 for k in (k0,k1,k2,k3)), "a at every step the stretch moves at c and E > 0: it stays forward in time")
P(abs(sp.N(k3[1],30))<1e-20 and sp.N(k3[2])<0 and abs(sp.N(k3[0]+k3[2],30))<1e-20, "a after the three boosts it goes straight down z")
P(sp.N(sp.tanh(zeta))>sp.N(1/sp.cosh(eta)), "a the runner along z (speed %s c) is faster than the stretch's speed along z after the first boost (%s c): he overtakes it"%(sp.N(sp.tanh(zeta),4),sp.N(1/sp.cosh(eta),4)))
# counters
Bx=lambda h: sp.Matrix([[sp.cosh(h/2),sp.sinh(h/2)],[sp.sinh(h/2),sp.cosh(h/2)]]); Bz=lambda h: sp.diag(sp.exp(-h/2),sp.exp(h/2))
q0=sp.Matrix([1,0]); q1=Bx(eta)*q0; q2=Bz(zeta)*q1; q3=Bx(-eta)*q2
for name,q in [("start",q0),("after the boost along x",q1),("after the runner along z",q2),("after the boost back along x",q3)]:
    print("     %-30s (q_0, q_x) = %s"%(name,[sp.N(w,5) for w in q]))
P(abs(sp.N(q3[0]))<1e-12 and abs(sp.N(q3[1]-1))<1e-12, "b the counters end at (q_0, q_x) = (0, 1): q_x alone, reached by three boosts")
print("ALL PASS" if all(ok) else "SOME FAIL")
