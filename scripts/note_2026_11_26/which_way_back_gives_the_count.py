"""which_way_back_gives_the_count.py
Question (26 Nov): with ONE way back, does judging the meeting of the two tips on the detector's time slice give the document's count N?
Two candidates for "the way back" of a walker r = (u, v), u = (u+, u-), v = (v+, v-):
  (a) the walker's own other strand: the second pair v, a solution of the SAME walk (in one half: v = (1/w) d_t u);
  (b) the retraced leg: the same amounts in the opposite counters, W = -T u (for each pair). It solves the walk with its shifts reversed
      (the walk run backward: the document's return leg, III.15a (B)).
The meeting of the tips: forward counter of the way out with the backward counter of the way back, u+ b- - u- b+."""
import numpy as np
from scipy.linalg import expm
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
I2=np.eye(2); T2=np.array([[0,1],[-1,0]],float); J2=np.array([[0,-1],[1,0]],float); A2=np.diag([1.,-1.])
AA=np.kron(I2,A2); TT=np.kron(I2,T2); JJ=np.kron(J2,I2); I4=np.eye(4)
a,c=1.0,1.0; rng=np.random.default_rng(2)
meet=lambda p,q: p[...,0]*q[...,1]-p[...,1]*q[...,0]          # forward of p with backward of q, minus the other way
# 1 between the walker's two pairs there is only ONE product that does not depend on where the turn JJ is started
u,v=rng.normal(size=2),rng.normal(size=2); res=True; others=False
for th in rng.uniform(0,2*np.pi,8):
    u2,v2=np.cos(th)*u-np.sin(th)*v,np.sin(th)*u+np.cos(th)*v
    res&=np.isclose(meet(u,v),meet(u2,v2))
    others|=not np.isclose(u[0]*v[0],u2[0]*v2[0]) and not np.isclose(u[0]*v[1]+u[1]*v[0],u2[0]*v2[1]+u2[1]*v2[0]) and not np.isclose(u[1]*v[1],u2[1]*v2[1])
check("1 (a) own strand: u+ v- - u- v+ is unchanged when the two pairs are turned into each other by any angle; the other three products of one pair with the other are not", res and others)
# 2 (b) the retraced leg gives the count, at every point, for ANY amounts
r=rng.normal(size=4); W=-TT@r
tot=meet(r[:2],W[:2])+meet(r[2:],W[2:])
check("2 (b) retraced leg W = -T u (same amounts, opposite counters): the meeting of the tips is u+^2 + u-^2 per pair, in total exactly the count N", np.isclose(tot,r@r))
# 3 the retraced leg solves the walk with the shifts reversed: T (-c A d_x + a T) T^-1 = +c A d_x + a T
check("3 (b) solves the walk run backward: T A T^-1 = -A, so T(-cA d_x + aT)T^-1 = +cA d_x + aT", np.allclose(T2@A2@np.linalg.inv(T2),-A2))
# 4 one speed, one half: own strand against retraced leg
res=True
for k in (0.0,0.5,2.0):
    G=-c*k*AA@JJ+a*TT; w=np.sqrt(c*c*k*k+a*a); eta=np.arcsinh(c*k/a)
    r=0.5*(I4+JJ@G/w)@rng.normal(size=4); u,v=r[:2],r[2:]; Wu=-T2@u
    res&=np.allclose(v,-np.array([np.exp(eta)*Wu[0],np.exp(-eta)*Wu[1]]))        # v = -diag(e^eta, e^-eta) W
    res&=np.isclose(abs(meet(u,v)),np.exp(-eta)*u[0]**2+np.exp(eta)*u[1]**2) and np.isclose(meet(u,Wu),u@u)
    if k==0: res&=np.allclose(v,-Wu)
check("4 one speed: the own strand is the retraced leg with the boost factors on it, v+ = -e^(eta) W+, v- = -e^(-eta) W-; they are the same only at rest", res)
# 5 a packet of speeds: (a) and (b) on the same lab slice
def packet(kc,sk,t=0.0,nk=601):
    ks=np.linspace(kc-5*sk,kc+5*sk,nk); dk=ks[1]-ks[0]; ck=np.exp(-(ks-kc)**2/(4*sk**2))
    xs=np.linspace(-45,75,2401); rr=np.zeros((len(xs),4))
    for k,cc in zip(ks,ck):
        G=-c*k*AA@JJ+a*TT; w=np.sqrt(c*c*k*k+a*a)
        Rk=0.5*(I4+JJ@G/w)@np.array([1.,0.,0.,0.]); Rk/=np.linalg.norm(Rk)
        if t: Rk=expm(t*G)@Rk
        rr+=cc*dk*(np.outer(np.cos(k*xs),Rk)+np.outer(np.sin(k*xs),JJ@Rk))
    return xs,rr
xs,rr=packet(1.0,0.6); N=np.sum(rr*rr,axis=1); dx=xs[1]-xs[0]
Wr=-(rr@TT.T)
b=meet(rr[:,:2],Wr[:,:2])+meet(rr[:,2:],Wr[:,2:]); aX=2*np.abs(meet(rr[:,:2],rr[:,2:]))
check("5 fast, broad packet, on the detector's time slice: (b) the retraced leg gives N at every point (largest difference %.1e)"%np.max(np.abs(b-N)), np.allclose(b,N))
pa=aX/(aX.sum()*dx); pn=N/(N.sum()*dx)
check("6 same packet, same slice: (a) the own strand still gives X, which is not N (%.0f%% of the peak apart after normalising)"%(100*np.max(np.abs(pa-pn))/pn.max()), np.max(np.abs(pa-pn))/pn.max()>0.02)
print("ALL PASS" if ok else "SOME FAILED")
