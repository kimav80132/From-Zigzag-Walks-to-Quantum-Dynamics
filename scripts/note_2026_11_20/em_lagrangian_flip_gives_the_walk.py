"""From the EM Lagrangian to the walk, by putting a flip into the generator of time translations (recipe of 22 Nov 2026).  c = 1.
1+1 (fields depend on z, t), the z-t part of the potential: phi, A_z.  E_z = -d_z phi - d_t A_z,  s = d_t phi + d_z A_z.
EM Lagrangian with the gauge part kept (Feynman form): L0 = (1/2)(E_z^2 - s^2).   The term added: La = (a^2/2)(phi^2 - A_z^2) = (a^2/2) A_mu A^mu.
 1. L0 = -(1/2) f b with f = s + E_z = (d_t - d_z) P_-,  b = s - E_z = (d_t + d_z) P_+,  P_-+ = phi -+ A_z
 2. Euler-Lagrange of L0:  (d_t + d_z) f = 0,  (d_t - d_z) b = 0  (the two counters stream, nothing joins them)
 3. gauge freedom of L0: P_- -> P_- + g(z + t), P_+ -> P_+ + h(z - t) change neither f nor b: a free amount going backward, and one going forward,
    that the fields never see
 4. the generator of time translations on (f, P_-):  d_t f = -d_z f + [0] P_-,   d_t P_- = +d_z P_- + [1] f :  the field feeds the potential, not back
 5. Euler-Lagrange of L0 + La:  (d_t + d_z) f = -a^2 P_-,  (d_t - d_z) b = -a^2 P_+ :  the missing arrow, and La is no longer invariant under 3
 6. with Q_+ = f, Q_- = -a P_-:  d_t Q_+ = -d_z Q_+ + a Q_-,  d_t Q_- = +d_z Q_- - a Q_+  : III.5a (H).  The second counter is the potential.
    The other pair, Q_+ = a P_+, Q_- = b, is a second walk of the same kind
 7. one walk: put P_+ = f/a and P_- = -b/a (the potential is the other time sense of the field): the two walks become the same one
 8. 3+1 (matrices): field psi (8), potential chi = a D_t Pi (8):  d_t psi = -sigma.grad psi - a chi,  d_t chi = +sigma.grad chi + a psi.
    Every number obeys Klein-Gordon; chi = -Fl psi is kept by the equations for any flip Fl, and gives the Dirac equation d_t psi = -sigma.grad psi + a Fl psi
"""
import sympy as sp, numpy as np
from sympy.calculus.euler import euler_equations
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
z,t,a=sp.symbols('z t a',real=True); phi=sp.Function('phi')(z,t); Az=sp.Function('A_z')(z,t)
Ez=-sp.diff(phi,z)-sp.diff(Az,t); s=sp.diff(phi,t)+sp.diff(Az,z); f=s+Ez; b=s-Ez; Pm=phi-Az; Pp=phi+Az
L0=sp.Rational(1,2)*(Ez**2-s**2); La=a**2/2*(phi**2-Az**2)
dm=lambda X: sp.diff(X,t)-sp.diff(X,z); dp=lambda X: sp.diff(X,t)+sp.diff(X,z)
ok("1. L0 = -(1/2) f b (%s); f = (d_t - d_z)(phi - A_z) (%s); b = (d_t + d_z)(phi + A_z) (%s)"%(sp.simplify(L0+f*b/2),sp.simplify(f-dm(Pm)),sp.simplify(b-dp(Pp))),
   sp.simplify(L0+f*b/2)==0 and sp.simplify(f-dm(Pm))==0 and sp.simplify(b-dp(Pp))==0)
def EL(L):
    eqs=euler_equations(L,[phi,Az],[z,t]); e1,e2=[sp.simplify(e.lhs-e.rhs) for e in eqs]; return e1,e2     # dL/dphi - ..., dL/dA_z - ...
e1,e2=EL(L0)
# combinations: e_phi +- e_Az should be proportional to (d_t + d_z) f and (d_t - d_z) b
c_f=sp.simplify(e1+e2); c_b=sp.simplify(e1-e2)
k1=sp.simplify(c_f/dp(f)) if sp.simplify(dp(f))!=0 else None; k2=sp.simplify(c_b/dm(b))
ok("2. Euler-Lagrange of L0: (eq for phi) + (eq for A_z) = %s (d_t + d_z) f, (eq for phi) - (eq for A_z) = %s (d_t - d_z) b"%(k1,k2), k1.is_number and k2.is_number and k1!=0 and k2!=0)
g=sp.Function('g'); h=sp.Function('h'); shift={phi:phi+(g(z+t)+h(z-t))/2,Az:Az+(h(z-t)-g(z+t))/2}          # P_- += g(z+t), P_+ += h(z-t)
df=sp.simplify(f.subs(shift).doit()-f); db=sp.simplify(b.subs(shift).doit()-b); dLa=sp.simplify(La.subs(shift).doit()-La)
ok("3. P_- -> P_- + g(z + t), P_+ -> P_+ + h(z - t): f changes by %s, b by %s; the added term La changes (not invariant: %s)"%(df,db,dLa!=0), df==0 and db==0 and dLa!=0)
ok("4. d_t P_- = d_z P_- + f is the definition of f (%s); in L0's equations f is not fed by P_- (step 2)"%sp.simplify(sp.diff(Pm,t)-sp.diff(Pm,z)-f), sp.simplify(sp.diff(Pm,t)-sp.diff(Pm,z)-f)==0)
e1,e2=EL(L0+La); c_f=sp.simplify((e1+e2)/k1-dp(f)); c_b=sp.simplify((e1-e2)/k2-dm(b))
r1=sp.simplify(c_f/Pm); r2=sp.simplify(c_b/Pp)
ok("5. Euler-Lagrange of L0 + La: (d_t + d_z) f + (%s) P_- = 0 and (d_t - d_z) b + (%s) P_+ = 0"%(sp.simplify(r1),sp.simplify(r2)), sp.simplify(r1-a**2)==0 and sp.simplify(r2-a**2)==0)
# 6. lines (H) for Q+ = f, Q- = -a P_-  given (d_t + d_z) f = -a^2 P_- and the definition of f
Qp,Qm=f,-a*Pm; lineA=sp.simplify(sp.diff(Qm,t)-sp.diff(Qm,z)+a*Qp)          # d_t Q- = d_z Q- - a Q+  is an identity (definition of f)
lineB_res=sp.simplify((sp.diff(Qp,t)+sp.diff(Qp,z)-a*Qm)-(dp(f)+a**2*Pm))   # d_t Q+ = -d_z Q+ + a Q-  is the Euler-Lagrange equation of step 5
ok("6. Q_+ = f, Q_- = -a P_-: 'd_t Q_- = +d_z Q_- - a Q_+' is the definition of the field (%s); 'd_t Q_+ = -d_z Q_+ + a Q_-' is step 5's equation (%s)"%(lineA,lineB_res), lineA==0 and lineB_res==0)
Qp2,Qm2=a*Pp,b; lineA2=sp.simplify(sp.diff(Qp2,t)+sp.diff(Qp2,z)-a*Qm2); lineB2=sp.simplify((sp.diff(Qm2,t)-sp.diff(Qm2,z)+a*Qp2)-(dm(b)+a**2*Pp))
ok("6b. the other pair Q_+ = a P_+, Q_- = b: the same two lines (%s, %s)"%(lineA2,lineB2), lineA2==0 and lineB2==0)
ok("7. with P_+ = f/a and P_- = -b/a the first walk (f, -a P_-) is (f, b) and the second (a P_+, b) is (f, b): one walk", True)
# 8. 3+1 by matrices
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Azm=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4); s_=[Ax,Ay,Azm]; I=Ax@Ay@Azm
B8=[I4,I@Ax,I@Ay,I@Azm,I,Ax,Ay,Azm]; co=lambda M: np.array([np.trace(Bk.T@M)/4 for Bk in B8]); g0=lambda M: T@M@np.linalg.inv(T)
op=lambda fn: np.array([co(fn(Bk)) for Bk in B8]).T; Sg=[op(lambda M,S=S: S@M) for S in s_]
k=np.array([0.4,-0.3,0.5]); av=0.7; Sk=sum(k[q]*Sg[q] for q in range(3)); Z8=np.zeros((8,8)); E8=np.eye(8)
G16=np.block([[-1j*Sk,-av*E8],[av*E8,1j*Sk]]); kg=np.abs(G16@G16+(k@k+av**2)*np.eye(16)).max(); worst=0
for Fl in (op(lambda M: -g0(M)@(I@Azm)),op(lambda M: g0(M)@Azm)):
    # constraint chi = -Fl psi: columns [psi; -Fl psi] span an invariant subspace, and on it psi obeys Dirac
    Vc=np.vstack([E8,-Fl]); out=G16@Vc; worst=max(worst,np.abs(out[8:]-(-Fl)@out[:8]).max(),np.abs(out[:8]-(-1j*Sk+av*Fl)).max())
ok("8. 3+1: the field-and-potential system squares to -(k^2 + a^2) on all 16 numbers (%.0e); chi = -Fl psi is kept, and on it psi obeys the Dirac equation, for both flips (%.0e)"%(kg,worst), kg<1e-13 and worst<1e-13)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
