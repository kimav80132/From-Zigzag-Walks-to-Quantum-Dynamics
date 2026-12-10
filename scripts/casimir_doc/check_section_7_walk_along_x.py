"""check_section_7_walk_along_x.py  (30 Nov 2026)
Checks for the draft of section 7 of the Casimir document, "The walk run along x, from wall to wall: what has settled and what has not".
Each check is one formula of the draft, in the draft's order.  c = 1."""
import sympy as sp, numpy as np, mpmath as mp, itertools
from scipy.linalg import expm
ok=True
def chk(n,cond,msg):
    global ok; ok&=bool(cond); print(('PASS' if cond else 'FAIL')+'  %2d. %s'%(n,msg))
a,s,L,A,w,D,t,x=sp.symbols('a s L A w Delta t x',positive=True)
M=sp.Matrix([[-s,a],[a,s]])
# 1. a number for d_t: shape zero at the ends of t
qq=(x**2-t**2)**2*(1+t)
chk(1,sp.simplify(sp.integrate(sp.exp(-s*t)*sp.diff(qq,t),(t,-x,x))-s*sp.integrate(sp.exp(-s*t)*qq,(t,-x,x)))==0,"added over t with e^{-st}, d_t becomes s when the amounts are zero at the ends of t")
# 2. one step, and one term per zigzag (N = 10, all sequences of choices)
N=10; av,sv,Lv=0.9,0.6,1.4; Dv=Lv/N; S=np.array([[1-sv*Dv,av*Dv],[av*Dv,1+sv*Dv]]); tot=np.zeros((2,2))
for seq in itertools.product((0,1),repeat=N+1):
    wgt=1.0
    for i in range(N): wgt*=S[seq[i+1],seq[i]]
    tot[seq[N],seq[0]]+=wgt
chk(2,np.allclose(tot,np.linalg.matrix_power(S,N)),"the product of the steps is the sum over all sequences of choices (N = 10)")
f,b=sp.symbols('f b',positive=True)
chk(3,sp.simplify(sp.limit((1-s*D)**(f/D)*(1+s*D)**(b/D),D,0)-sp.exp(-s*(f-b)))==0,"(1-sD)^(f/D) (1+sD)^(b/D) -> e^{-s(f-b)}: the weight of a zigzag that lands at t = f - b")
# 4. what s is: two flip rates
k=sp.sqrt(s**2+a**2); al,be=k+s,k-s; G=sp.Matrix([[-al,be],[al,-be]]); Dg=sp.diag(1,be/a)
chk(4,(M-(k*sp.eye(2)+Dg*G*Dg.inv())).applyfunc(sp.simplify)==sp.zeros(2,2) and sp.simplify(al*be-a**2)==0 and sp.simplify((al-be)/2-s)==0 and sp.simplify((al+be)/2-k)==0 and G[0,0]+G[1,0]==0 and G[0,1]+G[1,1]==0,
    "[[-s,a],[a,s]] = sqrt(s^2+a^2) 1 + D G D^-1; half difference of the flip rates = s, half sum = sqrt(s^2+a^2), product = a^2")
# 5. the wall: exact, then thick, then s/A -> 0
R=sp.sqrt(A**2+s**2); MA=sp.Matrix([[-s,A],[A,s]]); Pg=(sp.eye(2)+MA/R)/2; Pd=(sp.eye(2)-MA/R)/2
E=sp.cosh(w*R)*sp.eye(2)+sp.sinh(w*R)/R*MA
chk(5,(E-(sp.exp(w*R)*Pg+sp.exp(-w*R)*Pd)).applyfunc(lambda e: sp.simplify(e.rewrite(sp.exp)))==sp.zeros(2,2) and Pg.subs(s,0)==sp.Rational(1,2)*sp.Matrix([[1,1],[1,1]]),
    "wall: e^{wM} = e^{wR} Pg + e^{-wR} Pd exactly; Pg -> 1/2 [[1,1],[1,1]] as s/A -> 0")
# 6. the gap, and wall gap wall
Gp=sp.diag(sp.exp(-s*L),sp.exp(s*L)); H=sp.Rational(1,2)*sp.Matrix([[1,1],[1,1]])
chk(6,sp.simplify(sp.exp(L*sp.diag(-s,s))-Gp)==sp.zeros(2,2) and sp.simplify(H*Gp*H-sp.Rational(1,4)*(sp.exp(-s*L)+sp.exp(s*L))*sp.Matrix([[1,1],[1,1]]))==sp.zeros(2,2),
    "gap: diag(e^{-sL}, e^{sL}); wall gap wall = 1/4 (e^{-sL} + e^{sL}) [[1,1],[1,1]]")
chk(7,sp.simplify(sp.exp(-s*L)+sp.exp(s*L)-sp.exp(s*L)*(1+sp.exp(-2*s*L)))==0 and sp.simplify((sp.Matrix([[1,-1]])*Gp*sp.Matrix([1,1]))[0]+sp.exp(s*L)*(1-sp.exp(-2*s*L)))==0,
    "e^{-sL} + e^{sL} = e^{sL}(1 + e^{-2sL});  light, row (1 -1): -e^{sL}(1 - e^{-2sL})")
chk(8,sp.simplify(sp.exp(-2*s*L)/(1+sp.exp(-2*s*L))-1/(sp.exp(2*s*L)+1))==0 and sp.simplify(sp.exp(-2*s*L)/(1-sp.exp(-2*s*L))-1/(sp.exp(2*s*L)-1))==0,"shares 1/(e^{2sL}+1), 1/(e^{2sL}-1)")
# 9. the next order in 1/A: the gap longer by 1/A
mp.mp.dps=20
def E_soft(Av,Lv_): return -mp.quad(lambda sv_: mp.log(1+mp.exp(-2*mp.asinh(sv_/Av))*mp.exp(-2*sv_*Lv_)),[0,1,10,mp.inf])/mp.pi
e20,e40=E_soft(20,1),E_soft(40,1)
chk(9,abs(e20+mp.pi/24/(1+mp.mpf(1)/20))<1e-5 and abs(e40+mp.pi/24/(1+mp.mpf(1)/40))<1e-6,"wall of rate A: energy = -pi/24(L + 1/A) to first order (A L = 20: %s; 40: %s)"%(mp.nstr(e20,8),mp.nstr(e40,8)))
# 10. why the momentum: at s = 0 the count is 2 for every L
chk(10,(sp.Matrix([[1,1]])*Gp.subs(s,0)*sp.Matrix([1,1]))[0]==2,"s = 0: the count from wall to wall is 2 whatever L is")
# 11. the two clocks: f(t-L) + f(t+L) = 0 for the patterns of section 6; the count is the product over them
th=[(j-sp.Rational(1,2))*sp.pi/L for j in (1,2,5)]
chk(11,all(sp.simplify(sp.cos(v*(t-L))+sp.cos(v*(t+L)))==0 for v in th),"cos(theta_j (t-L)) + cos(theta_j (t+L)) = 0 at theta_j = (j - 1/2) pi/L")
Lm,sm=mp.mpf(3),mp.mpf('0.8')
chk(12,abs(mp.nprod(lambda j:1+sm**2/((j-mp.mpf(1)/2)*mp.pi/Lm)**2,[1,mp.inf])-mp.cosh(sm*Lm))<1e-10 and abs(mp.nprod(lambda j:1+sm**2/(j*mp.pi/Lm)**2,[1,mp.inf])-mp.sinh(sm*Lm)/(sm*Lm))<1e-10,
    "cosh(sL) = prod(1 + s^2/theta_j^2) (walker);  sinh(sL)/(sL) = prod(1 + s^2/theta_j^2) (light)")

# 13. the gap as a shift: e^{-L d_t} f = f - L f' + L^2/2 f'' - ... = f(t - L), on a polynomial (the series ends)
ft=t**4-3*t**2+t; ser=sum((-L)**m/sp.factorial(m)*sp.diff(ft,t,m) for m in range(6))
chk(13,sp.expand(ser-ft.subs(t,t-L))==0,"f - L f' + L^2/2 f'' - ... = f(t - L)")
# 14. the wall's matrix applied twice is the same as once; the product worked in two steps
d1,d2=sp.symbols('d1 d2'); HH=sp.Rational(1,2)*sp.Matrix([[1,1],[1,1]])
chk(14,HH*HH==HH and HH*sp.diag(d1,d2)==sp.Rational(1,2)*sp.Matrix([[d1,d2],[d1,d2]]) and sp.expand(HH*sp.diag(d1,d2)*HH-sp.Rational(1,4)*(d1+d2)*sp.Matrix([[1,1],[1,1]]))==sp.zeros(2,2),
    "1/2[[1,1],[1,1]] twice = once; wall x gap = 1/2[[d1,d2],[d1,d2]]; x wall = 1/4 (d1 + d2)[[1,1],[1,1]]")
# 15. the blur of a wall: e^{w s^2/2A} is a bell curve in t of variance w/A, added over t with e^{-st}; and the wall's own kernel is that bell curve for A large
sg=sp.symbols('sigma',positive=True); tt=sp.symbols('tt',real=True)
bell=sp.integrate(sp.exp(-s*tt)*sp.exp(-tt**2/(2*sg**2))/sp.sqrt(2*sp.pi*sg**2),(tt,-sp.oo,sp.oo))
chk(15,sp.simplify(bell-sp.exp(s**2*sg**2/2))==0 and sp.series(sp.sqrt(w**2-t**2),t,0,4).removeO()==w-t**2/(2*w),
    "int e^{-st} bell(t; variance sigma^2) dt = e^{s^2 sigma^2/2}, so e^{w s^2/2A} is sigma^2 = w/A; A sqrt(w^2 - t^2) = Aw - A t^2/2w + ...")
Av,wv=60.0,1.0; tv=np.linspace(-0.25,0.25,11); kern=np.array([float(mp.besseli(0,Av*mp.sqrt(wv**2-x_**2))) for x_ in tv]); gauss=np.exp(-Av*tv**2/(2*wv))
dev=np.max(np.abs(kern/kern[5]-gauss)/gauss)
chk(16,dev<0.04,"A = 60, w = 1 (width sqrt(w/A) = 0.129): the wall's kernel I0(A sqrt(w^2 - t^2)) is the bell curve of variance w/A to %.1f percent out to two widths (the far tails differ)"%(100*dev))
# 17. the speed: (al - be)/(al + be) = s/sqrt(s^2+a^2) = the imbalance the two-rate walk settles on
chk(17,sp.simplify((al-be)/(al+be)-s/k)==0 and sp.simplify(G*sp.Matrix([be,al]))==sp.zeros(2,1),"(al - be)/(al + be) = s/sqrt(s^2+a^2); the walk with rates al, be settles on (be, al)/(al+be)")
# 18. flips in the gap, by counting: (a/2) I0(a sqrt(L^2 - t^2)) added over t with e^{-st} is the off-diagonal entry of e^{LM}
a_,s_,L_=mp.mpf('0.9'),mp.mpf('0.6'),mp.mpf('1.4'); k_=mp.sqrt(a_**2+s_**2)
chk(18,abs(mp.quad(lambda x_: mp.exp(-s_*x_)*a_/2*mp.besseli(0,a_*mp.sqrt(L_**2-x_**2)),[-L_,0,L_])-a_/k_*mp.sinh(k_*L_))<1e-12,"zigzags with an odd number of corners, added over t with e^{-st} = a sinh(L sqrt(s^2+a^2))/sqrt(s^2+a^2)")

# 19. step 4: the slice of an observer moving at v. x_walker = (x + v t)/sqrt(1-v^2): the keep-going factor splits, s = a v/sqrt(1-v^2)
v=sp.symbols('v',positive=True); xw=(x+v*t)/sp.sqrt(1-v**2); s_v=a*v/sp.sqrt(1-v**2)
e_=sp.symbols('e_',positive=True)     # v = tanh(e_) keeps v below 1
d19=(a*xw-(sp.sqrt(s_v**2+a**2)*x+s_v*t)).subs(v,sp.tanh(e_))
chk(19,sp.simplify(d19.rewrite(sp.exp))==0 or all(abs(sp.N(d19.subs({e_:ee,a:0.9,x:1.3,t:tt_})))<1e-12 for ee in (0.2,1.1) for tt_ in (-0.7,0.4)),"a x_walker = sqrt(s^2+a^2) x + s t with s = a v/sqrt(1-v^2): e^{-a x_walker} = e^{-sqrt(s^2+a^2) x} e^{-s t}")
# 20. so the chances for him are the amounts times e^{-st} (and e^{-sqrt(s^2+a^2) x}, and the backward counter rescaled): they obey a walk with chances and two flip rates
Qp,Qm=sp.Function('Qp')(t,x),sp.Function('Qm')(t,x)
pp=sp.exp(-k*x-s*t)*Qp; pm=sp.exp(-k*x-s*t)*(a/be)*Qm
lines={sp.Derivative(Qp,x):-sp.diff(Qp,t)+a*Qm, sp.Derivative(Qm,x):a*Qp+sp.diff(Qm,t)}
r1=sp.simplify((sp.diff(pp,x)-(-sp.diff(pp,t)-al*pp+be*pm)).subs(lines)); r2=sp.simplify((sp.diff(pm,x)-(sp.diff(pm,t)+al*pp-be*pm)).subs(lines))
chk(20,r1==0 and r2==0,"p = e^{-sqrt(s^2+a^2) x} e^{-s t} (Q+, (a/be) Q-) obeys d_x p+ = -d_t p+ - al p+ + be p-,  d_x p- = +d_t p- + al p+ - be p-: chances, flip rates al and be")
print('ALL PASS' if ok else 'SOME FAIL')
