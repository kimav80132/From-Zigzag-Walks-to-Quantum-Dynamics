"""Clarification (22 Nov 2026): the other counter is not "a flipped field"; the field is the effective flip rate made by the dephasing between
the two flipping parts; and calling either part "the field" is the same thing.  Checked against the master's III.15f and V.4.   c = 1.
Four detectors in 1+1, no outside field (III.15f (A) with b = 0):  D+ u+ = a u-,  D+ v+ = a v-,  D- u- = -a u+,  D- v- = -a v+,  D+- = d_t +- d_x.
Hands: r+- = (u+-, v+-), rho+- = u^2 + v^2, theta+- = atan2(v, u), W = u+ v- - v+ u-.
 0. my earlier naming is symmetric: the field-and-potential system d_t psi = -d_z psi - a chi, d_t chi = +d_z chi + a psi goes into itself under
    psi <-> chi with z -> -z and a -> -a: neither part is "the" field
 1. what the other time sense does to one hand, exactly:  a r- = alpha+ r+ + beta+ (v+, -u+)  with
        beta+ = a (-W)/rho+   (a TURN of the forward hand: where a field's rate b+ sits, III.15f (3))
        alpha+ = a (u+ u- + v+ v-)/rho+   (a STRETCH of the forward hand)
    and the same for the backward hand with rho-
 2. one clock at rapidity eta: beta+ = a e^{-eta}, beta- = a e^{+eta}, alpha = 0.  Read as a potential (b+- = Phi -+ A, units e = hbar = 1):
    Phi = a cosh eta = the energy, A = a sinh eta = the momentum; and its field, D- beta+ - D+ beta-, is zero (a turn only: VI.2 (B))
 3. two clocks together (rapidities 0.3 and 1.1): the turning rates beta+- vary from place to place, and their field D- beta+ - D+ beta- is NOT zero:
    the dephasing between the two flipping parts makes a field on each hand that no choice of clock-zeros removes
 4. is that field Maxwell's, with the walker's own count or flow as its source?  d_x E_eff against rho and against the flow: not proportional
"""
import numpy as np
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
a=1.0
def clock(eta,phase=0.0,amp=1.0):
    w,k=a*np.cosh(eta),a*np.sinh(eta)
    def Q(x,t):
        e=amp*np.exp(1j*(k*x-w*t+phase)); return np.exp(eta/2)*e, -1j*np.exp(-eta/2)*e      # complex (Q+, Q-); u = Re, v = Im
    return Q
def hands(Qs,x,t):
    qp=sum(Q(x,t)[0] for Q in Qs); qm=sum(Q(x,t)[1] for Q in Qs); return qp.real,qp.imag,qm.real,qm.imag
d=1e-5
def D(fn,x,t,sgn): return (fn(x,t+d)-fn(x,t-d))/(2*d)+sgn*(fn(x+d,t)-fn(x-d,t))/(2*d)
def rates(Qs,x,t):
    up,vp,um,vm=hands(Qs,x,t); W=up*vm-vp*um; rp,rm=up*up+vp*vp,um*um+vm*vm
    return a*(-W)/rp, a*(-W)/rm, a*(up*um+vp*vm)/rp, -a*(up*um+vp*vm)/rm, rp, rm
# 0. symmetry of the field-and-potential naming (1+1): generator on (psi, chi) for a mode e^{ikz}
k=0.7; G=lambda k,a_: np.array([[-1j*k,-a_],[a_,1j*k]]); Sw=np.array([[0,1],[1,0]])
ok("0. psi <-> chi with z -> -z and a -> -a carries the field-and-potential system into itself (%.0e): the two parts are on the same footing"%np.abs(Sw@G(k,a)@Sw-G(-k,-a)).max(), np.allclose(Sw@G(k,a)@Sw,G(-k,-a)))
Qs=[clock(0.3,0.4,1.0),clock(1.1,-0.9,0.7)]; x0,t0=0.37,0.81
# the lines themselves
f=lambda i: (lambda x,t: hands(Qs,x,t)[i]); up,vp,um,vm=hands(Qs,x0,t0)
res=max(abs(D(f(0),x0,t0,+1)-a*um),abs(D(f(1),x0,t0,+1)-a*vm),abs(D(f(2),x0,t0,-1)+a*up),abs(D(f(3),x0,t0,-1)+a*vp))
bp,bm,alp,alm,rp,rm=rates(Qs,x0,t0)
dec=max(abs(a*um-(alp*up+bp*vp)),abs(a*vm-(alp*vp-bp*up)),abs(-a*up-(alm*um+bm*vm)),abs(-a*vp-(alm*vm-bm*um)))
thp=lambda x,t: np.arctan2(hands(Qs,x,t)[1],hands(Qs,x,t)[0]); thm=lambda x,t: np.arctan2(hands(Qs,x,t)[3],hands(Qs,x,t)[2])
lrp=lambda x,t: 0.5*np.log(hands(Qs,x,t)[0]**2+hands(Qs,x,t)[1]**2)
ok("1. the four lines hold (%.0e); a r- = alpha+ r+ + beta+ (v+, -u+) and the same for the other hand (%.0e); the forward hand turns at -beta+ (%.0e) and stretches at alpha+ (%.0e)"
   %(res,dec,abs(D(thp,x0,t0,+1)+bp),abs(D(lrp,x0,t0,+1)-alp)), res<1e-8 and dec<1e-12 and abs(D(thp,x0,t0,+1)+bp)<1e-7 and abs(D(lrp,x0,t0,+1)-alp)<1e-7)
eta=0.6; Q1=[clock(eta)]; bp1,bm1,al1,_,_,_=rates(Q1,x0,t0)
Fld=lambda Qq,x,t: D(lambda x,t: rates(Qq,x,t)[0],x,t,-1)-D(lambda x,t: rates(Qq,x,t)[1],x,t,+1)
ok("2. one clock at rapidity %.1f: beta+ = %.6f = a e^-eta, beta- = %.6f = a e^+eta, alpha = %.0e; as a potential: Phi = %.6f = a cosh eta (energy), A = %.6f = a sinh eta (momentum); its field %.0e"
   %(eta,bp1,bm1,abs(al1),(bp1+bm1)/2,(bm1-bp1)/2,abs(Fld(Q1,x0,t0))), abs(bp1-a*np.exp(-eta))<1e-12 and abs(bm1-a*np.exp(eta))<1e-12 and abs(al1)<1e-12 and abs(Fld(Q1,x0,t0))<1e-6)
pts=[(0.37,0.81),(1.9,0.2),(-0.8,1.7),(2.6,2.3)]; F2=[Fld(Qs,x,t) for x,t in pts]
ok("3. two clocks together: the field of the turning rates, D- beta+ - D+ beta-, at four points: %s (not zero)"%np.round(F2,4), min(abs(v) for v in F2)>1e-3)
# 4. Maxwell with the walker's own source?  E_eff = (1/2)(D- beta+ - D+ beta-);  compare d_x E_eff with rho = rho+ + rho- and with the flow rho+ - rho-
Ee=lambda x,t: 0.5*Fld(Qs,x,t); dxE=[(Ee(x+1e-3,t)-Ee(x-1e-3,t))/2e-3 for x,t in pts]
rho=[rates(Qs,x,t)[4]+rates(Qs,x,t)[5] for x,t in pts]; flow=[rates(Qs,x,t)[4]-rates(Qs,x,t)[5] for x,t in pts]
r1=np.array(dxE)/np.array(rho); r2=np.array(dxE)/np.array(flow)
ok("4. d_x E_eff over the count: %s; over the flow: %s: neither ratio is constant, so this field is not Maxwell's with the walker's own count or flow as source"
   %(np.round(r1,3),np.round(r2,3)), np.ptp(r1)>0.05*np.abs(r1).max() and np.ptp(r2)>0.05*np.abs(r2).max())
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
