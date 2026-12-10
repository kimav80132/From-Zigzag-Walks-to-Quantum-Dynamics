"""one_way_back_or_two.py
Proposal (26 Nov): ONE way back. The walker's other strand (the second pair) IS the return leg, and the chance of an event is
(forward strand) x (backward strand) where the two tips meet, over the total.
Test: X(x) = 2 |u+ v- - u- v+|   (forward counter of one pair times backward counter of the other: one way back)
against  N(x) = u+^2 + u-^2 + v+^2 + v-^2   (the document's count, III.15a: every route out times every route back from the detector).
r = (u+, u-, v+, v-), on a wavelength d_t R = G R, G = -ck AA JJ + a TT; one half only (Pi+)."""
import numpy as np
from scipy.linalg import expm
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
I2=np.eye(2); T2=np.array([[0,1],[-1,0]],float); J2=np.array([[0,-1],[1,0]],float)
AA=np.kron(I2,np.diag([1.,-1.])); TT=np.kron(I2,T2); JJ=np.kron(J2,I2); I4=np.eye(4)
a,c=1.0,1.0
G=lambda k: -c*k*AA@JJ+a*TT
w=lambda k: np.sqrt(c*c*k*k+a*a)
Pp=lambda k: 0.5*(I4+JJ@G(k)/w(k))
X=lambda r: 2*abs(r[...,0]*r[...,3]-r[...,1]*r[...,2]); N=lambda r: np.sum(r*r,axis=-1)
rng=np.random.default_rng(0)
# 1 one speed: the second pair is the first with the senses swapped and the boost factors e^(-eta), e^(+eta)
res=True
for k in (0.0,0.5,2.0):
    r=Pp(k)@rng.normal(size=4); eta=np.arcsinh(c*k/a); u,v=r[:2],r[2:]
    res&=np.allclose(v,[np.exp(eta)*u[1],-np.exp(-eta)*u[0]])
    res&=np.isclose(N(r),np.cosh(eta)*X(r))
check("1 one speed: v+ = e^(eta) u-, v- = -e^(-eta) u+ (the other strand = the first, senses swapped, boosted); N = cosh(eta) X at every point", res)
# 2 so for ONE speed the two give the same distribution in x (they differ by one constant factor)
k0=1.2; x=np.linspace(-20,20,801); R0=Pp(k0)@np.array([1.,0.3,0,0])
r=np.array([(np.cos(k0*xx)*I4+np.sin(k0*xx)*JJ)@R0 for xx in x])
check("2 one speed: X(x)/N(x) is the same number at every x, a/w = 1/cosh(eta)", np.allclose(X(r)/N(r),a/w(k0)))
# 3 a packet: many speeds. Build it in the + half and compare the two normalised distributions
def packet(kc,sk,t=0.0,nk=601):
    ks=np.linspace(kc-5*sk,kc+5*sk,nk); dk=ks[1]-ks[0]; ck=np.exp(-(ks-kc)**2/(4*sk**2))
    xs=np.linspace(-45,75,2401); r=np.zeros((len(xs),4)); wts=[]
    for k,cc in zip(ks,ck):
        Rk=Pp(k)@np.array([1.,0.,0.,0.]); Rk=Rk/np.linalg.norm(Rk)
        Rt=expm(t*G(k))@Rk if t else Rk
        r+=cc*dk*(np.outer(np.cos(k*xs),Rt)+np.outer(np.sin(k*xs),JJ@Rt)); wts.append((k,cc*cc))
    return xs,r,np.array(wts)
def stats(xs,r):
    n=N(r); xx=X(r); dx=xs[1]-xs[0]
    return n.sum()*dx, xx.sum()*dx, (xs*n).sum()/n.sum(), (xs*xx).sum()/xx.sum(), n/(n.sum()*dx), xx/(xx.sum()*dx)
xs,r,wts=packet(0.0,0.05); tn,tx,mn,mx,pn,px=stats(xs,r)
check("3 a slow, narrow packet (speeds near 0): the two normalised distributions agree (largest difference %.1e of the peak)"%(np.max(np.abs(pn-px))/pn.max()), np.max(np.abs(pn-px))/pn.max()<5e-3)
xs,r,wts=packet(1.0,0.6); tn,tx,mn,mx,pn,px=stats(xs,r)
mean_aw=(wts[:,1]*a/w(wts[:,0])).sum()/wts[:,1].sum()
check("4 a fast, broad packet: total X / total N = the average of a/w over its speeds (%.4f against %.4f): one way back counts a fast part less"%(tx/tn,mean_aw), abs(tx/tn-mean_aw)<2e-3)
check("5 and the two normalised distributions differ (largest difference %.0f%% of the peak)"%(100*np.max(np.abs(pn-px))/pn.max()), np.max(np.abs(pn-px))/pn.max()>0.02)
# 6 both totals are kept in time within one half
xs2,r2,_=packet(1.0,0.6,t=8.0); tn2,tx2,mn2,mx2,_,_=stats(xs2,r2)
check("6 in one half both totals stay the same in time (N: %.5f -> %.5f; X: %.5f -> %.5f)"%(tn,tn2,tx,tx2), abs(tn2/tn-1)<2e-3 and abs(tx2/tx-1)<2e-3)
check("7 after a time 8 the centres have moved by %.2f (N) and %.2f (X): the two counts travel at different mean speeds"%(mn2-mn,mx2-mx), abs((mn2-mn)-(mx2-mx))>0.05)
# 8 for one speed X is the proper count: X^2 = N^2 - (flow/c)^2, flow/c = forward squares minus backward squares
res=True
for k in (0.0,0.5,2.0):
    r=Pp(k)@rng.normal(size=4); flow=r@AA@r
    res&=np.isclose(X(r)**2,N(r)**2-flow**2)
check("8 one speed: X^2 = N^2 - (flow/c)^2, so X is the count in the walker's own frame (the proper count)", res)
print("ALL PASS" if ok else "SOME FAILED")
