"""draft_new_names_checks.py  (9 Dec 2026)   Checks for the draft "The eight counters by time sense and by boost".
NEW NAMES on the raw counters of IV.4 / IV.5a:
  forward in time :  f_0 = u_1,  f_x = u_2,  f_y = u_3,  f_xy = u_4
  backward in time:  b_0 = v_3,  b_x = -v_4,  b_y = v_1,  b_xy = -v_2   (signs chosen so that every pair obeys Part III's two lines as they stand
                     and a boost reads the same on both fours; the first run of this script, with b_x = v_4, b_xy = v_2, failed check 5)
NEW FORM of the lines:  d_t u = -c (A.grad) u + a T v,   d_t v = -c (A.grad) v + a T u     (the flip joins the two fours)
DOCUMENT'S FORM (IV.5a (14)):  d_t u' = (-c A.grad + a T) u',  d_t v' = (-c A.grad + a T) v'
"""
import sympy as sp, itertools
x,y,z,t=sp.symbols('x y z t',real=True); c,a=sp.symbols('c a',positive=True); h=sp.Rational(1,2)
Ax=sp.Matrix([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]]); Ay=sp.Matrix([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]]); Az=sp.diag(1,-1,-1,1)
T=sp.Matrix([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]]); I4=sp.eye(4); Z4=sp.zeros(4,4); om=Ax*Ay*Az; A=[Ax,Ay,Az]
blk=lambda p,q,r,s: sp.Matrix(sp.BlockMatrix([[p,q],[r,s]]))
N=['f_0','f_x','f_y','f_xy','b_0','b_x','b_y','b_xy']
F={k:sp.Function(k)(x,y,z,t) for k in N}
u=sp.Matrix([F['f_0'],F['f_x'],F['f_y'],F['f_xy']]); v=sp.Matrix([F['b_y'],-F['b_xy'],F['b_0'],-F['b_x']])
grad=lambda w: Ax*sp.diff(w,x)+Ay*sp.diff(w,y)+Az*sp.diff(w,z)
ru=-c*grad(u)+a*T*v; rv=-c*grad(v)+a*T*u
rate={'f_0':ru[0],'f_x':ru[1],'f_y':ru[2],'f_xy':ru[3],'b_y':rv[0],'b_xy':-rv[1],'b_0':rv[2],'b_x':-rv[3]}
ok=[]
def P(flag,msg): ok.append(bool(flag)); print(("PASS " if flag else "FAIL ")+msg)
def tex(e):
    s=sp.latex(sp.expand(e))
    for k in N:
        nm=k.replace('f_xy','f_{xy}').replace('b_xy','b_{xy}')
        s=s.replace(sp.latex(F[k]),nm)
    return s
print("THE EIGHT LINES (new names):")
for k in N: print("   d_t %-5s = %s"%(k,str(sp.expand(rate[k])).replace('(x, y, z, t)','').replace('Derivative','d')))

# 1. the flip: against the three direction matrices, square -1, joins each f to the b with the same subscript
G=blk(Z4,T,T,Z4); A8=[blk(k,Z4,Z4,k) for k in A]
P(G*G==-sp.eye(8) and all(G*k+k*G==sp.zeros(8,8) for k in A8), "1 the flip of the new form goes against each of the three direction matrices and its square is -1")
pairs=[('f_0','b_0'),('f_x','b_x'),('f_y','b_y'),('f_xy','b_xy')]
def flip_part(k): return sp.expand(rate[k]).coeff(a)
good=all(set(flip_part(p).free_symbols|flip_part(q).free_symbols)-{x,y,z,t}==set() and sp.simplify(flip_part(p)**2-F[q]**2)==0 and sp.simplify(flip_part(q)**2-F[p]**2)==0 for p,q in pairs)
P(good, "2 in each line the flip term is plus or minus a times the counter with the same subscript in the other four, and nothing else")
print("     flip terms:",{k:str(flip_part(k)).replace('(x, y, z, t)','') for k in N})

# 2. a boost never mixes the fours; subscripts are the boost that brings the counter in
e=lambda i: sp.Matrix([1 if j==i else 0 for j in range(4)])
P(Ax*e(0)==e(1) and Ay*e(0)==e(2) and Ay*Ax*e(0)==e(3) and Ax*e(2)==-e(3) and Ay*e(2)==e(0) and Ay*Ax*e(2)==-e(1),
  "3 boosts on the starting counters: A_x f_0 = f_x, A_y f_0 = f_y, A_y A_x f_0 = f_xy;  A_x b_0 = b_x, A_y b_0 = b_y, A_y A_x b_0 = b_xy (b_0 = v_3, b_x = -v_4, b_y = v_1, b_xy = -v_2): the same on both fours")
# 3. alone, with nothing sideways: up or down z
P([Az[i,i] for i in range(4)]==[1,-1,-1,1], "4 alone: f_0, f_xy, b_y, b_x go up z;  f_x, f_y, b_0, b_xy go down z")

# 4. nothing varying sideways: four pairs, each Part III's two lines with Q+ = the one that goes up z, Q- = the one that goes down z
nos={k:sp.Function(k)(z,t) for k in N}; sub={F[k]:nos[k] for k in N}
r1={k:sp.expand(rate[k].subs(sub).doit()) for k in N}
upz={'f_0':1,'f_x':-1,'f_y':-1,'f_xy':1,'b_0':-1,'b_x':1,'b_y':1,'b_xy':-1}
good=True
for p,q in pairs:
    Qp,Qm=(p,q) if upz[p]==1 else (q,p)
    good=good and sp.simplify(r1[Qp]-(-c*sp.diff(nos[Qp],z)+a*nos[Qm]))==0 and sp.simplify(r1[Qm]-(c*sp.diff(nos[Qm],z)-a*nos[Qp]))==0
P(good, "5 nothing varying sideways: each pair obeys Part III's two lines exactly, d_t Q+ = -c d_z Q+ + a Q-, d_t Q- = +c d_z Q- - a Q+, with Q+ the counter of the pair that goes up z and Q- the one that goes down z")

# 5. each counter obeys the Klein-Gordon equation
KG=True
for k in N:
    second=sp.expand(sum(sp.diff(rate[k],F[j])*rate[j] for j in N)) if False else None
r2={}
for k in N:
    expr=rate[k]; d2=0
    # time derivative of the rate: replace d_t of each counter by its rate
    d2=sp.diff(expr,t)
    for j in N:
        d2=d2.subs(sp.Derivative(F[j],t),rate[j])
    for j in N:
        for q in (x,y,z):
            d2=d2.subs(sp.Derivative(F[j],q,t),sp.diff(rate[j],q)).subs(sp.Derivative(F[j],t,q),sp.diff(rate[j],q))
    lap=c**2*(sp.diff(F[k],x,2)+sp.diff(F[k],y,2)+sp.diff(F[k],z,2))-a**2*F[k]
    KG=KG and sp.simplify(sp.expand(d2.doit()-lap))==0
P(KG, "6 each of the eight counters obeys d_t^2 = c^2 (d_x^2 + d_y^2 + d_z^2) - a^2")

# 6. the same system as the document's: u' = (u+v)/sqrt2, v' = omega (u-v)/sqrt2
rr=1/sp.sqrt(2); X=blk(rr*I4,rr*I4,rr*om,-rr*om); T8=blk(T,Z4,Z4,T)
P((X*X.T-sp.eye(8)).applyfunc(sp.simplify)==sp.zeros(8,8) and all(X*k-k*X==sp.zeros(8,8) for k in A8) and (X*G-T8*X).applyfunc(sp.simplify)==sp.zeros(8,8),
  "7 u' = (u + v)/sqrt2, v' = omega (u - v)/sqrt2 is a rotation of the eight counters that leaves the direction matrices alone and turns the new flip into the document's: the two forms are one system")
d=sp.symbols('f_0 f_x f_y f_xy b_0 b_x b_y b_xy',real=True); col=sp.Matrix([d[0],d[1],d[2],d[3],d[6],-d[7],d[4],-d[5]])
docc=(X*col).applyfunc(sp.simplify); up_,vp_=docc[:4,:],docc[4:,:]
old={'f_t':up_[0],'b_y':-up_[1],'b_x':up_[2],'f_z':-up_[3],'f_x':vp_[0],'b_z':-vp_[1],'b_t':-vp_[2],'f_y':vp_[3]}
print("     the document's present counters in the new ones:")
for k in ['f_t','b_t','f_x','b_x','f_y','b_y','f_z','b_z']: print("       old %-3s = %s"%(k,sp.factor(old[k])))

# 7. the walker at rest (the document's v' = T u'), in the new names
tt=sp.symbols('t',real=True); cs,sn=sp.cos(a*tt),sp.sin(a*tt)
upr=sp.Matrix([cs,0,-sn,0]); new=(X.T*sp.Matrix.vstack(upr,T*upr)).applyfunc(sp.simplify); un,vn=new[:4,:],new[4:,:]
rest={'f_0':un[0],'f_x':un[1],'f_y':un[2],'f_xy':un[3],'b_y':vn[0],'b_xy':-vn[1],'b_0':vn[2],'b_x':-vn[3]}
print("     the walker at rest:",{k:sp.simplify(w) for k,w in rest.items()})
fu=[sp.simplify((un.T*k*un)[0]) for k in A]; fv=[sp.simplify((vn.T*k*vn)[0]) for k in A]
P((sp.diff(new,tt)-a*G*new).applyfunc(sp.simplify)==sp.zeros(8,1) and fu==[-1,0,0] and fv==[1,0,0] and sp.simplify((un.T*un)[0])==1 and sp.simplify((vn.T*vn)[0])==1,
  "8 the walker at rest obeys the new lines; the forward four (count 1) flows along -x at c, the backward four (count 1) along +x at c; total flow 0")
P(all(sp.simplify(rest[p]**2+rest[q]**2-sp.Rational(1,2))==0 for p,q in pairs), "9 at rest each pair holds the same total, 1/2 of 2, and the amount passes between its two counters at the rate a")

# 8. no flip: the fields
def fields(u,v): return dict(s=h*(u[0]-v[2]),Ez=h*(u[0]+v[2]),Bx=h*(v[0]+u[2]),Ey=-h*(v[0]-u[2]),By=h*(v[3]-u[1]),Ex=h*(v[3]+u[1]),Bz=-h*(u[3]+v[1]),p=h*(v[1]-u[3]))
f=fields(u,v); r=fields(ru.subs(a,0),rv.subs(a,0)); E=[f['Ex'],f['Ey'],f['Ez']]; B=[f['Bx'],f['By'],f['Bz']]; X3=(x,y,z)
curl=lambda V:[sp.diff(V[2],y)-sp.diff(V[1],z),sp.diff(V[0],z)-sp.diff(V[2],x),sp.diff(V[1],x)-sp.diff(V[0],y)]
Zr=lambda q: sp.simplify(sp.expand(q.doit()))==0
rE=[r['Ex'],r['Ey'],r['Ez']]; rB=[r['Bx'],r['By'],r['Bz']]
P(all(Zr(rE[i]-(c*curl(B)[i]-c*sp.diff(f['s'],X3[i]))) for i in range(3)) and all(Zr(rB[i]-(-c*curl(E)[i]-c*sp.diff(f['p'],X3[i]))) for i in range(3))
  and Zr(r['s']+c*sum(sp.diff(E[i],X3[i]) for i in range(3))) and Zr(r['p']+c*sum(sp.diff(B[i],X3[i]) for i in range(3))),
  "10 no flip: with the fields printed below the eight lines are d_t E = c curl B - c grad s, d_t B = -c curl E - c grad p, d_t s = -c div E, d_t p = -c div B")

print('     fields:',{k:str(sp.factor(w)).replace('(x, y, z, t)','') for k,w in f.items()})
# the backward four as a column (b_0, b_x, b_y, b_xy) = K v
K=sp.Matrix([[0,0,1,0],[0,0,0,-1],[1,0,0,0],[0,-1,0,0]])
Ab=[K*k*K.inv() for k in A]; Fb=K*T; Ff=T*K.inv()
print('     on the column (b_0, b_x, b_y, b_xy): A_x ->',Ab[0].tolist(),' A_y ->',Ab[1].tolist(),' A_z ->',Ab[2].tolist())
print('     flip: d_t f gets a *',Ff.tolist(),'b ;  d_t b gets a *',Fb.tolist(),'f')
P(Ab[0]==Ax and Ab[1]==Ay and Ab[2]==-Az and Ff==Az and Fb==-Az, '12 in the order (b_0, b_x, b_y, b_xy) the backward four has the direction matrices A_x, A_y, -A_z; the flip is d_t f = ... + a A_z b, d_t b = ... - a A_z f')
# 9. count and flow
us=sp.Matrix(sp.symbols('u1:5',real=True)); vs=sp.Matrix(sp.symbols('v1:5',real=True))
P(all(sp.expand(sum((us.T*k*us)[0] for k in [A[i]])**1)==sp.expand((us.T*A[i]*us)[0]) for i in range(3)) and sp.expand(sum(((us.T*k*us)[0])**2 for k in A)-((us.T*us)[0])**2)==0,
  "11 one four alone: (flow)^2 = (count)^2: each four by itself moves at c (IV.5a (A))")

# 10. the flip is the only one, up to a renaming of the backward four that no boost notices
pp,pq=sp.symbols('p p1',real=True)
m=sp.Matrix(8,8,sp.symbols('m0:64',real=True))
gen=sp.Matrix(4,4,sp.symbols('g0:16',real=True)); eqs=[]
for k in A: eqs+=list(gen*k+k*gen)
sol=sp.solve(eqs,list(gen),dict=True)[0]; gsol=gen.subs(sol); nfree=len(gsol.free_symbols)
Pm=pp*T+pq*T*om; W=pp*I4+pq*om; Qm=(Pm/(pp**2+pq**2))
Fg=blk(Z4,Pm,Qm,Z4); Wn=blk(I4,Z4,Z4,W)
P(nfree==2 and (Fg*Fg+sp.eye(8)).applyfunc(sp.simplify)==sp.zeros(8,8) and all((Wn*k-k*Wn)==sp.zeros(8,8) for k in A8) and (Wn*Fg*Wn.inv()-G).applyfunc(sp.simplify)==sp.zeros(8,8),
  "13 every flip that goes against the three direction matrices, carries each four into the other and has square -1 is  u-rate = (p T + p' T omega) v, v-rate = (p T + p' T omega) u / (p^2 + p'^2); renaming the backward four by p + p' omega (which commutes with every boost) turns it into the one used here")

# 11. the new counters in the document's present ones (IV.5a (10): u, v), and back
du=sp.Matrix(sp.symbols('u1:5',real=True)); dv=sp.Matrix(sp.symbols('v1:5',real=True))
nw=(X.T*sp.Matrix.vstack(du,dv)).applyfunc(sp.simplify); nu,nv=nw[:4,:],nw[4:,:]
newn={'f_0':nu[0],'f_x':nu[1],'f_y':nu[2],'f_xy':nu[3],'b_y':nv[0],'b_xy':-nv[1],'b_0':nv[2],'b_x':-nv[3]}
want={'f_0':rr*(du[0]-dv[3]),'f_x':rr*(du[1]+dv[2]),'f_y':rr*(du[2]-dv[1]),'f_xy':rr*(du[3]+dv[0]),'b_0':rr*(du[2]+dv[1]),'b_x':rr*(dv[0]-du[3]),'b_y':rr*(du[0]+dv[3]),'b_xy':rr*(dv[2]-du[1])}
P(all(sp.simplify(newn[k]-want[k])==0 for k in N), "14 f_0 = (u_1 - v_4)/r2, f_x = (u_2 + v_3)/r2, f_y = (u_3 - v_2)/r2, f_xy = (u_4 + v_1)/r2, b_0 = (u_3 + v_2)/r2, b_x = (v_1 - u_4)/r2, b_y = (u_1 + v_4)/r2, b_xy = (v_3 - u_2)/r2   (u, v the document's present counters, r2 = sqrt 2)")
back=(X*col).applyfunc(sp.simplify)
wantb=[rr*(d[0]+d[6]),rr*(d[1]-d[7]),rr*(d[2]+d[4]),rr*(d[3]-d[5]),rr*(d[3]+d[5]),rr*(d[4]-d[2]),rr*(d[1]+d[7]),rr*(d[6]-d[0])]
P(all(sp.simplify(back[i]-wantb[i])==0 for i in range(8)), "15 u_1 = (f_0 + b_y)/r2, u_2 = (f_x - b_xy)/r2, u_3 = (f_y + b_0)/r2, u_4 = (f_xy - b_x)/r2, v_1 = (f_xy + b_x)/r2, v_2 = (b_0 - f_y)/r2, v_3 = (f_x + b_xy)/r2, v_4 = (b_y - f_0)/r2")
# LaTeX of the eight lines for the draft
print("\nLATEX of the eight lines:")
for k in N: print("\\partial_t "+k.replace('_xy','_{xy}')+" &= "+tex(rate[k])+"\\\\")
print("\nALL PASS" if all(ok) else "\nSOME FAIL")
