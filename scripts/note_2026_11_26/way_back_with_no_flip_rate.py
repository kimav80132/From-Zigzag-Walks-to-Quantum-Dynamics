"""way_back_with_no_flip_rate.py
Question (26 Nov): what happens to "forward leg x way back" in the electromagnetic case, where the flip rate is zero, the backward counter
is a times the potential (draft IV.5f (D) 11: Q+ = f the field, Q- = -a P the potential) and reads zero, and the potential is a gauge?
r = (u+, u-, v+, v-); one wavelength k > 0, one half; G = -ck AA JJ + a TT; w^2 = c^2k^2 + a^2.
 N = sum of the four squares;  X = 2|u+ v- - u- v+| (own strand);  retraced leg W = -T u."""
import numpy as np
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
I2=np.eye(2); T2=np.array([[0,1],[-1,0]],float); J2=np.array([[0,-1],[1,0]],float)
AA=np.kron(I2,np.diag([1.,-1.])); TT=np.kron(I2,T2); JJ=np.kron(J2,I2); I4=np.eye(4)
c,k=1.0,0.8; seed=np.array([0.9,0.2,-0.4,0.7])
def half(a):
    G=-c*k*AA@JJ+a*TT; w=np.sqrt(c*c*k*k+a*a); r=0.5*(I4+JJ@G/w)@seed; return r,w
N=lambda r: r@r; X=lambda r: 2*abs(r[0]*r[3]-r[1]*r[2])
As=[1.0,0.1,1e-3,1e-6]
check("1 at every flip rate, X/a = N/w (a = 1, 0.1, 1e-3, 1e-6)", all(np.isclose(X(half(a)[0])/a,N(half(a)[0])/half(a)[1],rtol=1e-9) for a in As))
r0,w0=half(0.0)
check("2 with a = 0 the backward counters read exactly zero and the wave is all in the forward ones", np.allclose(r0[[1,3]],0) and N(r0)>0.1)
check("3 so with a = 0 the own-strand product X is zero, and N = f_u^2 + f_v^2, the field squared", np.isclose(X(r0),0) and np.isclose(N(r0),r0[0]**2+r0[2]**2))
# the potential P = -(backward counter)/a stays finite as a -> 0, and tends to field/(2ck), turned a quarter (from the other pair)
res=True
for a in (1e-3,1e-5):
    r,w=half(a); Pu,Pv=-r[1]/a,-r[3]/a
    res&=np.isclose(Pv,r[0]/(w+c*k),rtol=1e-9) and np.isclose(Pu,-r[2]/(w+c*k),rtol=1e-9)
    res&=np.isclose(Pv,r0[0]/(2*c*k),rtol=1e-2) and np.isclose(Pu,-r0[2]/(2*c*k),rtol=1e-2)
check("4 the potential P = -(backward counter)/a stays finite as a -> 0: P_v -> f_u/(2ck), P_u -> -f_v/(2ck): each pair's potential comes from the OTHER pair's field", res)
a=1e-6; r,w=half(a); Pu,Pv=-r[1]/a,-r[3]/a
check("5 the limit of X/a is field x potential taken across the two pairs, 2|f_u P_v - f_v P_u| = N/(ck): intensity over frequency", np.isclose(2*abs(r[0]*Pv-r[2]*Pu),N(r0)/(c*k),rtol=1e-5))
# within one pair, field x potential over a wavelength averages to zero: the count needs the second pair
xs=np.linspace(0,2*np.pi/k,2001)[:-1]; a=1e-6; rr=np.array([(np.cos(k*x)*I4+np.sin(k*x)*JJ)@r for x in xs])
same=np.mean(rr[:,0]*(-rr[:,1]/a)); crossm=np.mean(rr[:,0]*(-rr[:,3]/a)-rr[:,2]*(-rr[:,1]/a))
check("6 field x potential inside ONE pair averages to zero over a wavelength (%.1e); across the two pairs it does not (%.4f)"%(same,crossm), abs(same)<1e-9 and abs(crossm)>1e-2)
# the retraced leg at a = 0
W=-TT@r0; meet=(r0[0]*W[1]-r0[1]*W[0])+(r0[2]*W[3]-r0[3]*W[2])
check("7 the retraced leg still gives N at a = 0, and it sits entirely in the backward counters, which nothing fills when there is no flip", np.isclose(meet,N(r0)) and np.allclose(W[[0,2]],0))
# how the two behave under a boost of the wave (k -> k e^eta, amounts of light x e^eta: draft IV.5e (G) (7))
eta=0.7; rb=np.exp(eta)*r0; kb=k*np.exp(eta)
check("8 boost of a light wave: N grows by e^(2 eta) per unit length, like frequency squared; N/(ck) grows by e^(eta), like 1/length: the same number per pulse",
      np.isclose(N(rb)/N(r0),np.exp(2*eta)) and np.isclose((N(rb)/(c*kb))/(N(r0)/(c*k)),np.exp(eta)))
print("ALL PASS" if ok else "SOME FAILED")
