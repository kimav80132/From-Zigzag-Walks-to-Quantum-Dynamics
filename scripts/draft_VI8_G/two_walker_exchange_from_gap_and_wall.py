"""two_walker_exchange_from_gap_and_wall.py  (30 Nov 2026)
Question: does "one walker at most in a pattern" (VI.8a, VI.5a) give the two-walker column odd under exchange?
Two walkers at one tilt s: column C (2x2: entries ff, fb, bf, bb). Each walker goes on by the one-walker matrix: C -> E C E^T  (VI.1 (D)'s free step).
"Two in one pattern": row l of the pattern (left eigenvector of the stretch's matrix), weight l C l^T.
Run: python3 two_walker_exchange_from_gap_and_wall.py"""
import sympy as sp
s,a,A,w,L=sp.symbols('s a A w L',positive=True)
p,q,r,t=sp.symbols('p q r t')
C=sp.Matrix([[r,p],[q,t]])                       # ff=r, fb=p, bf=q, bb=t
M=lambda fl: sp.Matrix([[-s,fl],[fl,s]])
ok=True
def chk(n,name,c):
    global ok; ok&=bool(c); print(('PASS' if c else 'FAIL'),f'{n}.',name)
def rows(Mx):                                     # the rows that read the two patterns of a stretch
    return [v.T for (_,_,vs) in Mx.T.eigenvects() for v in vs]
def rule(Mx): return [sp.simplify((l*C*l.T)[0]) for l in rows(Mx)]
# 1 one stretch alone (flip rate a): the rule leaves a 2-dimensional set of columns: it contains an even one
sol1=sp.solve(rule(M(a)),[r,t],dict=True)[0]
C1=C.subs(sol1)
even=sp.simplify(C1.subs({p:1,q:1})); odd=sp.simplify(C1.subs({p:1,q:-1}))
chk(1,'one stretch: the rule fixes ff and bb only; fb and bf stay free (odd AND even columns pass)',set(sol1.keys())=={r,t} and even.T==even and odd.T==-odd)
# 2 both give the count's two-walker weight: E C E^T = C (weight 1 = det E), so the count cannot tell them apart
E=sp.simplify((M(a)*L).exp())
chk(2,'both are kept by the stretch with weight 1 = the two-walker term of det(1+E): the count alone does not decide',
    sp.simplify(E*even*E.T-even)==sp.zeros(2,2) and sp.simplify(E*odd*E.T-odd)==sp.zeros(2,2) and sp.simplify(E.det())==1)
# 3 the gap (a = 0): patterns are f and b  ->  ff = bb = 0
g=rule(sp.Matrix([[-s,0],[0,s]]))
chk(3,'gap, no flips: the patterns are forward and backward; the rule says ff = 0 and bb = 0',sp.solve(g,[r,t],dict=True)[0]=={r:0,t:0})
# 4 the wall (flip rate A): with ff = bb = 0 its rule says fb + bf = 0, for any A > 0
wl=[sp.simplify(e.subs({r:0,t:0})) for e in rule(M(A))]
chk(4,'wall, flip rate A: with ff = bb = 0 its rule is (a number not 0) x (fb + bf) = 0  ->  fb = -bf',
    all(sp.simplify(e/(p+q)).free_symbols<= {s,A} and sp.simplify(e/(p+q))!=0 for e in wl))
solboth=sp.solve(g+rule(M(A)),[r,t,q],dict=True)
chk(5,'gap and wall together: the only column left is fb = -bf, ff = bb = 0 (odd under exchange)',solboth==[{r:0,t:0,q:-p}])
# 6 large A: the wall's growing pattern is (1,1) = forward + backward: VI.1 (D)'s polarization with v = e_f, e_b, e_f + e_b
one=sp.Matrix([[1,1]])
chk(6,'with the wall pattern (1,1):  (1 1) C (1 1)^T = ff + fb + bf + bb',sp.expand((one*C*one.T)[0])==r+p+q+t)
# 7 the odd column is kept by every stretch and by wall.gap.wall; and has nothing on two-in-one-state for EVERY column v
Odd=sp.Matrix([[0,1],[-1,0]]); P=sp.simplify((M(A)*w).exp()*(sp.Matrix([[-s,0],[0,s]])*L).exp()*(M(A)*w).exp())
v1,v2=sp.symbols('v1 v2'); v=sp.Matrix([[v1,v2]])
chk(7,'odd column: P Odd P^T = Odd for P = wall.gap.wall, and v Odd v^T = 0 for every v',sp.simplify(P*Odd*P.T-Odd)==sp.zeros(2,2) and sp.expand((v*Odd*v.T)[0])==0)
# 8 the even column that passes the gap's rule does not pass after a wall: weight on two forward
Ev=sp.Matrix([[0,1],[1,0]]); Ew=sp.simplify((M(A)*w).exp()); after=sp.simplify(Ew*Ev*Ew.T)
val=after[0,0].subs({s:sp.Rational(3,10),A:2,w:1}).evalf()
print('   even column after one wall (s = 0.3, A = 2, w = 1): weight on two forward =',sp.N(val,6))
chk(8,'even column: after a wall it has weight on two forward (not 0)',abs(val)>1e-3)
# 9 two walkers at DIFFERENT tilts: an even column across the two tilts never has two in one pattern, and is kept
s1,s2=sp.Rational(3,10),sp.Rational(7,10)
def Ex(sv,fl,ln): return (sp.Matrix([[-sv,fl],[fl,sv]])*ln).exp()
import itertools
Eb=sp.diag(Ex(s1,2,1),Ex(s2,2,1)).evalf()
Cx=sp.zeros(4,4); Cx[0,2]=1; Cx[2,0]=1            # forward at tilt 1 with forward at tilt 2, even
Cn=Eb*Cx*Eb.T
blocks_same=max(abs(x) for x in list(Cn[0:2,0:2])+list(Cn[2:4,2:4]))
chk(9,'different tilts: the even column across two tilts has nothing in the same-tilt blocks after a wall (the rule never touches it)',blocks_same<1e-12 and (Cn-Cn.T).norm()<1e-12)
# 10 flips in the gap too (flip rate a, not equal to A, tilt not 0): the gap's two patterns and the wall's are different directions; only the odd column is left
num={s:sp.Rational(3,10),a:sp.Rational(1,2),A:2}
eqs=[sp.nsimplify(e.subs(num)) for e in rule(M(a))+rule(M(A))]
sol10=sp.solve(eqs,[r,t,q],dict=True)
chk(10,'flips in the gap (a = 0.5, A = 2, s = 0.3): gap and wall together leave only ff = bb = 0, bf = -fb',len(sol10)==1 and all(sp.simplify(sol10[0][k_]-v_)==0 for k_,v_ in {r:0,t:0,q:-p}.items()))
# 11 at tilt 0 with flips in the gap the gap's and the wall's patterns are the same two, (1,1) and (1,-1): the even column passes; so the tilt must not be 0
M0=lambda fl: sp.Matrix([[0,fl],[fl,0]])
Ev0=sp.Matrix([[1,0],[0,-1]])       # even, nothing on two in (1,1) or two in (1,-1)
z=[ (sp.Matrix([[1,1]])*Ev0*sp.Matrix([1,1]))[0], (sp.Matrix([[1,-1]])*Ev0*sp.Matrix([1,-1]))[0] ]
kept=sp.simplify((M0(A)*w).exp()*Ev0*((M0(A)*w).exp()).T-Ev0)
chk(11,'tilt 0, flips in the gap: an even column passes the rule in gap and wall and is kept (the tilt must not be 0)',z==[0,0] and kept==sp.zeros(2,2) and Ev0.T==Ev0)
print('ALL PASS' if ok else 'SOME FAIL')
