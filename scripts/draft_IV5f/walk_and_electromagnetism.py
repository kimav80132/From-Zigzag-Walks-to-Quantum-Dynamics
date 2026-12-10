"""Checks for the draft section IV.5f, "The walk and electromagnetism" (22 Nov 2026), in the document's own convention:
frame M = s + B.R + E.A + p omega  (s = s_t, B = the three sums, E = the three differences, p = d_t of IV.5b (1)), mirror image M~ = T M T^-1,
flip term of IV.5b (12): -a M~ R_yz (own plane (y,z)), clock axis z (A_z diagonal), named counters f_k, b_k of IV.5a (H).  c = 1.
Item numbers are those of the draft section.  (The slit run of (G) is scripts/note_2026_11_20/massless_walk_through_a_slit.py; it takes two minutes.)
"""
import numpy as np, sympy as sp
from scipy.linalg import expm, null_space
from sympy.calculus.euler import euler_equations
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
rng=np.random.default_rng(31)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4); Z4=np.zeros((4,4)); A=[Ax,Ay,Az]; om=Ax@Ay@Az; Ryz=Ay@Az
B8=[I4,om@Ax,om@Ay,om@Az,om,Ax,Ay,Az]                              # order (s, B_x, B_y, B_z | p, E_x, E_y, E_z)
co=lambda M: np.array([np.trace(Bk.T@M)/4 for Bk in B8]); Mof=lambda n: sum(n[i]*B8[i] for i in range(8)); til=lambda M: T@M@np.linalg.inv(T)
op=lambda f: np.array([co(f(Bk)) for Bk in B8]).T; Sg=[op(lambda M,S=S: S@M) for S in A]; Fl=op(lambda M: -til(M)@Ryz); E8=np.eye(8)
xh=np.array([1.,0,0])
print("(A) Maxwell's equations with two more numbers, and the flip")
w=0
for _ in range(20):
    s,p=rng.normal(size=2); E,B,k=rng.normal(size=3),rng.normal(size=3),rng.normal(size=3); n=np.concatenate([[s],B,[p],E])
    st=-sum(k[q]*Sg[q] for q in range(3))@n                                        # d_t n = -i (k.sigma) n ; compare with grad -> i k
    w=max(w,np.abs(st[5:8]-(np.cross(k,B)-k*s)).max(),np.abs(st[1:4]-(-np.cross(k,E)-k*p)).max(),abs(st[0]+k@E),abs(st[4]+k@B))
    fl=Fl@n; w=max(w,np.abs(fl[5:8]-(-np.cross(E,xh)-p*xh)).max(),np.abs(fl[1:4]-(np.cross(B,xh)-s*xh)).max(),abs(fl[0]-B[0]),abs(fl[4]-E[0]))
G=lambda k,a: -1j*sum(k[q]*Sg[q] for q in range(3))+a*Fl
k=rng.normal(size=3); a=0.7
ok("A1-A2. streaming: d_t E = curl B - grad s, d_t B = -curl E - grad p, d_t s = -div E, d_t p = -div B; flip: d_t E = -a E x x^ - a p x^, d_t B = +a B x x^ - a s x^, d_t s = a B_x, d_t p = a E_x (%.0e); every number: generator squared = -(k^2 + a^2) (%.0e)"
   %(w,np.abs(G(k,a)@G(k,a)+(k@k+a*a)*E8).max()), w<1e-13 and np.abs(G(k,a)@G(k,a)+(k@k+a*a)*E8).max()<1e-13)
print("(B) the four pairs")
h=0.5
Nm=np.array([[h,0,0,0,0,0,-h,0],[0,0,h,0,h,0,0,0],[0,-h,0,0,0,0,0,h],[0,0,0,-h,0,-h,0,0],[0,0,0,-h,0,h,0,0],[0,h,0,0,0,0,0,h],[0,0,h,0,-h,0,0,0],[h,0,0,0,0,0,h,0]])
P=np.zeros((8,8)); P[0,0]=1; P[1,4]=1; P[2,7]=1; P[3,3]=-1; P[4,6]=-1; P[5,2]=1; P[6,1]=-1; P[7,5]=-1       # y = P X, y = (f_t,f_x,f_y,f_z,b_t,b_x,b_y,b_z)
NY=Nm@np.linalg.inv(P); C=np.linalg.inv(NY)                                                                    # y = C n
def named(n): s_,Bx,By,Bz,p,Ex,Ey,Ez=n; return np.array([s_+Ez,Bx-Ey,By+Ex,Bz+p,s_-Ez,Bx+Ey,By-Ex,Bz-p])
n=rng.normal(size=8); swap=np.block([[Z4,I4],[I4,Z4]]); adv=C@Sg[2]@np.linalg.inv(C)
ok("B3. f_t = s + E_z, b_t = s - E_z; f_z = B_z + p, b_z = B_z - p; f_y = B_y + E_x, b_y = B_y - E_x; f_x = B_x - E_y, b_x = B_x + E_y (%.0e); the advance along z is +1 on the four f and -1 on the four b (%.0e); exchanging every f_k with b_k is the mirror image M~ (%.0e)"
   %(np.abs(C@n-named(n)).max(),np.abs(adv-np.diag([1,1,1,1,-1,-1,-1,-1])).max(),np.abs(NY@swap@C-op(til)).max()), np.allclose(C@n,named(n)) and np.allclose(adv,np.diag([1,1,1,1,-1,-1,-1,-1])) and np.allclose(NY@swap@C,op(til)))
Fn=C@Fl@np.linalg.inv(C); lab=["f_t","f_x","f_y","f_z","b_t","b_x","b_y","b_z"]
joins=sorted("%s<-%s%s"%(lab[i],"+" if Fn[i,j]>0 else "-",lab[j]) for i in range(4) for j in range(8) if abs(Fn[i,j])>1e-12)
ok("B4. the document's flip in the named counters: %s (and back with the other sign): IV.5c (10)'s flip terms"%joins, joins==["f_t<-+b_x","f_x<--b_t","f_y<-+b_z","f_z<--b_y"] and np.allclose(Fn,-Fn.T))
print("(C) the z-t polarizations and the gauge part")
kk=1.3; dt=-1j*kk; grad=np.array([0,0,1j*kk])
def fields(phi,Av): Av=np.array(Av,complex); return dt*phi+grad@Av, -grad*phi-dt*Av, np.cross(grad,Av)
def lines(s,E,B): return max(np.abs(dt*E-(np.cross(grad,B)-grad*s)).max(),np.abs(dt*B+np.cross(grad,E)).max(),abs(dt*s+grad@E),abs(grad@B))
pol={"x":(0,[1,0,0]),"y":(0,[0,1,0]),"z":(0,[0,0,1]),"t":(1,[0,0,0]),"z+t":(1,[0,0,1]),"z-t":(-1,[0,0,1])}; r={q:fields(*v) for q,v in pol.items()}
ok("C5. s = d_t phi + div A, E, B from a potential obey (1) with p = 0 (%.0e); polarization z: only s = E_z; t: the same pair with the other sign; z+t (along k): all zero (%.0e); x, y: s = 0"
   %(max(lines(*v) for v in r.values()),abs(r["z+t"][0])+np.abs(r["z+t"][1]).max()+np.abs(r["z+t"][2]).max()),
   max(lines(*v) for v in r.values())<1e-14 and abs(r["z"][0]-r["z"][1][2])<1e-14 and abs(r["t"][0]+r["z"][0])<1e-14 and abs(r["z+t"][0])+np.abs(r["z+t"][1]).max()<1e-14 and abs(r["x"][0])<1e-14)
print("(D) the Lagrangian, one space dimension")
z,t,asym=sp.symbols('z t a',real=True); phi=sp.Function('phi')(z,t); Azs=sp.Function('A_z')(z,t)
Ez=-sp.diff(phi,z)-sp.diff(Azs,t); ss=sp.diff(phi,t)+sp.diff(Azs,z); f=ss+Ez; b=ss-Ez; Pm=phi-Azs; Pp=phi+Azs
L0=sp.Rational(1,2)*(Ez**2-ss**2); La=asym**2/2*(phi**2-Azs**2); dm=lambda X: sp.diff(X,t)-sp.diff(X,z); dp=lambda X: sp.diff(X,t)+sp.diff(X,z)
def EL(L): e=euler_equations(L,[phi,Azs],[z,t]); return [sp.simplify(q.lhs-q.rhs) for q in e]
e1,e2=EL(L0); c6=sp.simplify(L0+f*b/2)==0 and sp.simplify(f-dm(Pm))==0 and sp.simplify(b-dp(Pp))==0 and sp.simplify(e1+e2-dp(f))==0 and sp.simplify(e1-e2-dm(b))==0
ok("D6-D7. L0 = (1/2)(E_z^2 - s^2) = -(1/2) f b, f = (d_t - d_z)(phi - A_z), b = (d_t + d_z)(phi + A_z); Euler-Lagrange: (d_t + d_z) f = 0, (d_t - d_z) b = 0", c6)
g=sp.Function('g'); hh=sp.Function('h'); sh={phi:phi+(g(z+t)+hh(z-t))/2,Azs:Azs+(hh(z-t)-g(z+t))/2}
c8=sp.simplify(f.subs(sh).doit()-f)==0 and sp.simplify(b.subs(sh).doit()-b)==0 and sp.simplify(La.subs(sh).doit()-La)!=0
ok("D8. gauge freedom: P_- -> P_- + g(z + t), P_+ -> P_+ + h(z - t) change neither f nor b; the added term is not invariant under it", c8)
e1,e2=EL(L0+La); c10=sp.simplify(e1+e2-dp(f)-asym**2*Pm)==0 and sp.simplify(e1-e2-dm(b)-asym**2*Pp)==0
Qp,Qm=f,-asym*Pm; c11=sp.simplify(sp.diff(Qm,t)-sp.diff(Qm,z)+asym*Qp)==0 and sp.simplify((sp.diff(Qp,t)+sp.diff(Qp,z)-asym*Qm)-(dp(f)+asym**2*Pm))==0
Qp2,Qm2=asym*Pp,b; c11b=sp.simplify(sp.diff(Qp2,t)+sp.diff(Qp2,z)-asym*Qm2)==0 and sp.simplify((sp.diff(Qm2,t)-sp.diff(Qm2,z)+asym*Qp2)-(dm(b)+asym**2*Pp))==0
ok("D10-D11. with (a^2/2)(phi^2 - A_z^2) added: (d_t + d_z) f = -a^2 P_-, (d_t - d_z) b = -a^2 P_+; (Q_+, Q_-) = (f, -a P_-) and (a P_+, b) each obey III.5a (H)", c10 and c11 and c11b)
Sw=np.array([[0,1],[1,0]]); G2=lambda k_,a_: np.array([[-1j*k_,-a_],[a_,1j*k_]])
ok("D12. the field-and-potential pair goes into itself under exchange of the two parts with z -> -z, a -> -a (%.0e): both are the field, each the other's potential"%np.abs(Sw@G2(0.7,1.0)@Sw-G2(-0.7,-1.0)).max(), np.allclose(Sw@G2(0.7,1.0)@Sw,G2(-0.7,-1.0)))
print("(E) three dimensions")
eps=np.zeros((3,3,3)); eps[0,1,2]=eps[1,2,0]=eps[2,0,1]=1; eps[0,2,1]=eps[2,1,0]=eps[1,0,2]=-1
Dt=np.zeros((8,8)); Dt[0,0]=1; Dt[4,4]=1
for q in range(3): Dt[5+q,1+q]=-1; Dt[1+q,5+q]=-1
Dj=[]
for j in range(3):
    D=np.zeros((8,8)); D[0,1+j]=1; D[4,5+j]=1; D[5+j,0]=-1; D[1+j,4]=-1
    for q in range(3):
        for r_ in range(3): D[1+q,1+r_]+=eps[q,j,r_]; D[5+q,5+r_]+=-eps[q,j,r_]
    Dj.append(D)
e13=max(np.abs(Dj[j]+Sg[j]@Dt).max() for j in range(3)); L=-np.linalg.inv(Dt)@Fl/a
c14=max(max(np.abs(Dj[j]@L-Dt@L@Sg[j]).max() for j in range(3)),np.abs(a*Dt@L@Fl-E8).max())
Sk=sum(k[q]*Sg[q] for q in range(3)); G16=np.block([[-1j*Sk,-a*E8],[a*E8,1j*Sk]]); Vc=np.vstack([E8,-Fl]); out=G16@Vc
c15=max(np.abs(G16@G16+(k@k+a*a)*np.eye(16)).max(),np.abs(out[8:]-(-Fl)@out[:8]).max(),np.abs(out[:8]-G(k,a)).max())
pl=["phi","A_x","A_y","A_z","chi","C_x","C_y","C_z"]; fl_=["s","B_x","B_y","B_z","p","E_x","E_y","E_z"]; La_=L*a
tab=", ".join("%s = %s%s/a"%(pl[i],"-" if La_[i][np.abs(La_[i])>1e-12][0]<0 else "",fl_[np.nonzero(np.abs(La_[i])>1e-12)[0][0]]) for i in range(8))
ok("E13-E15. the field from the two potentials is one operator (D_j = -sigma_j D_t, %.0e); psi is the field of Pi = -(1/a) D_t^-1 Fl psi (%.0e); the field-and-potential system obeys Klein-Gordon on all 16 numbers and keeps chi = -Fl psi, on which it is the eight lines (%.0e)"%(e13,c14,c15), e13<1e-14 and c14<1e-13 and c15<1e-13)
print("      for the document's flip: "+tab)
ok("E16. that table: phi = -B_x/a, A = (-p, -E_z, E_y)/a, chi = -E_x/a, C = (-s, B_z, -B_y)/a", tab=="phi = -B_x/a, A_x = -p/a, A_y = -E_z/a, A_z = E_y/a, chi = -E_x/a, C_x = -s/a, C_y = B_z/a, C_z = -B_y/a")
print("(F) the gauge freedom")
bar_sgn=np.array([1,-1,-1,-1,1,-1,-1,-1]); bar=lambda M: Mof(bar_sgn*co(M))
n0=rng.normal(size=8)+1j*rng.normal(size=8); kq=np.array([0.4,-0.3,0.5])
Msol=lambda x,t_: Mof((expm(G(kq,a)*t_)@n0*np.exp(1j*kq@x)).real); th=lambda x,t_: 0.8*np.sin(0.7*x[0]-0.2*x[1]+0.5*x[2]+0.3*t_)+0.4*x[1]*t_
Mp=lambda x,t_: Msol(x,t_)@expm(th(x,t_)*Ryz); d=1e-5; x0=np.array([0.3,-0.2,0.6]); t0=0.4; e3=np.eye(3)
Dx=lambda fn,i: (fn(x0+d*e3[i],t0)-fn(x0-d*e3[i],t0))/(2*d); Dtt=lambda fn: (fn(x0,t0+d)-fn(x0,t0-d))/(2*d)
free=Dtt(Mp)+sum(A[i]@Dx(Mp,i) for i in range(3))+a*til(Mp(x0,t0))@Ryz; gau=free-(Dtt(th)*Mp(x0,t0)+sum(Dx(th,i)*A[i] for i in range(3))@Mp(x0,t0))@Ryz
M0,M1=Msol(x0,t0),Mp(x0,t0)
ok("F17. M e^{theta R_yz} obeys IV.5b (12) with the term (d_t theta + grad theta . A) M R_yz added (%.0e; without it %.2f); count, flow and M R_yz Mbar do not see the rotation (%.0e)"
   %(np.abs(gau).max(),np.abs(free).max(),max(np.abs(M1@M1.T-M0@M0.T).max(),np.abs(M1@Ryz@bar(M1)-M0@Ryz@bar(M0)).max())), np.abs(gau).max()<1e-8 and np.abs(free).max()>1e-2 and np.abs(M1@M1.T-M0@M0.T).max()<1e-12)
rows=[np.array([co((-til(Bj@Bi)@Ryz)-(-til(Bj)@Ryz)@Bi) for Bi in B8]).T for Bj in B8]; NS=null_space(np.vstack(rows))
nm=["1","R_yz","R_zx","R_xy","omega","A_x","A_y","A_z"]; span=[nm[i] for i in range(8) if np.abs(NS[i]).max()>1e-9]; anti=[nm[i] for i in range(8) if np.allclose(B8[i].T,-B8[i])]
ok("F18. constant right factors: with a = 0 all 8 keep the equation, and %s keep the count (four angles); with the flip those that commute with it are %s, and of these only R_yz keeps the count: one rotation"%(anti,span),
   NS.shape[1]==4 and set(span)=={"1","R_yz","A_y","A_z"} and set(anti)=={"R_yz","R_zx","R_xy","omega"} and [q for q in anti if q in span]==["R_yz"])
print("(G) the walk with no flip rate")
blk=lambda M: np.block([[M,Z4],[Z4,M]]); A8=[blk(M) for M in A]; Ni=np.linalg.inv(Nm)
U=lambda kv: expm(-1j*kv[2]*A8[2])@expm(-1j*kv[1]*A8[1])@expm(-1j*kv[0]*A8[0]); Uz=U((0,0,0.7))
moves=[(E8+sz*A8[2])/2@(E8+sy*A8[1])/2@(E8+sx*A8[0])/2 for sx in (1,-1) for sy in (1,-1) for sz in (1,-1)]
def light(kv,polv):
    kh=kv/np.linalg.norm(kv); e=polv-(polv@kh)*kh; e/=np.linalg.norm(e); n_=np.zeros(8,complex); n_[5:8]=e; n_[1:4]=np.cross(kh,e); return n_
def run(sc,Tt=4):
    k0=np.array([0.3,0.2,0.35])/sc; sig=0.06/sc; nt=Tt*sc; num=den=leak=0
    for _ in range(200):
        kv=k0+sig*rng.normal(size=3); nn=light(kv,rng.normal(size=3)); nl=Nm@(np.linalg.matrix_power(U(kv),nt)@(Ni@nn)); nc=np.exp(-1j*np.linalg.norm(kv)*nt)*nn
        num+=np.sum(np.abs(nl-nc)**2); den+=np.sum(np.abs(nc)**2); leak+=abs(nl[0])**2+abs(nl[4])**2
    return np.sqrt(num/den),np.sqrt(leak/den)
res=[run(sc) for sc in (1,2,4,8)]
ok("G19-G20. one tick is 8 moves whose weights add to the identity (%.0e); along the clock axis it is a pure shift (%.0e); absolute weights per counter add to %.0f; a packet of light against Maxwell, tick halved each time: error %.3f, %.3f, %.3f, %.3f, size of s and p %.3f, %.3f, %.3f, %.3f"
   %(np.abs(sum(moves)-E8).max(),np.abs(Uz-np.diag(np.diag(Uz))).max(),sum(np.abs(m) for m in moves).sum(axis=1)[0],res[0][0],res[1][0],res[2][0],res[3][0],res[0][1],res[1][1],res[2][1],res[3][1]),
   np.abs(sum(moves)-E8).max()<1e-15 and all(0.4<res[i+1][0]/res[i][0]<0.6 and 0.4<res[i+1][1]/res[i][1]<0.6 for i in range(3)))
print("(H) the potential each time sense makes for the other")
def clock(eta,ph=0.0,amp=1.0):
    w_,k_=np.cosh(eta),np.sinh(eta); return lambda x,t_: (np.exp(eta/2)*amp*np.exp(1j*(k_*x-w_*t_+ph)), -1j*np.exp(-eta/2)*amp*np.exp(1j*(k_*x-w_*t_+ph)))
def hands(Qs,x,t_): qp=sum(Q(x,t_)[0] for Q in Qs); qm=sum(Q(x,t_)[1] for Q in Qs); return qp.real,qp.imag,qm.real,qm.imag
def rates(Qs,x,t_):
    up,vp,um,vm=hands(Qs,x,t_); W=up*vm-vp*um; rp,rm=up*up+vp*vp,um*um+vm*vm; return (-W)/rp,(-W)/rm,(up*um+vp*vm)/rp
D1=lambda fn,x,t_,sg: (fn(x,t_+d)-fn(x,t_-d))/(2*d)+sg*(fn(x+d,t_)-fn(x-d,t_))/(2*d)
Fld=lambda Qs,x,t_: D1(lambda x,t_: rates(Qs,x,t_)[0],x,t_,-1)-D1(lambda x,t_: rates(Qs,x,t_)[1],x,t_,+1)
eta=0.6; b1=rates([clock(eta)],0.37,0.81); two=[clock(0.3,0.4,1.0),clock(1.1,-0.9,0.7)]
ok("H21-H22. one clock at rapidity %.1f: the rotation rates are a e^-eta and a e^+eta (%.0e), no stretch (%.0e); as a potential, a cosh eta and a sinh eta; its field %.0e. Two clocks together: the field of the rotation rates is %.3f (not zero)"
   %(eta,max(abs(b1[0]-np.exp(-eta)),abs(b1[1]-np.exp(eta))),abs(b1[2]),abs(Fld([clock(eta)],0.37,0.81)),Fld(two,0.37,0.81)), abs(b1[0]-np.exp(-eta))<1e-12 and abs(b1[2])<1e-12 and abs(Fld([clock(eta)],0.37,0.81))<1e-6 and abs(Fld(two,0.37,0.81))>1e-3)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
