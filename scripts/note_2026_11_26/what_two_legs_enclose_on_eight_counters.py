"""what_two_legs_enclose_on_eight_counters.py
Question (27 Nov 2026): in 1+1 the forward leg and the return leg enclose areas. In 3+1, is what they enclose an area, a volume,
a hypervolume, or a combination?
Matrices of the draft's IV.4 (5): A_x, A_y, A_z (direction matrices, runs), T (flip). R_yz = A_yA_z, R_zx = A_zA_x, R_xy = A_xA_y (turns),
w = A_xA_yA_z (the draft's omega). Real counters throughout; a complex number appears nowhere."""
import numpy as np, itertools
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1.,-1.,1.]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); A=[Ax,Ay,Az]; I4=np.eye(4)
R=[Ay@Az,Az@Ax,Ax@Ay]; w=Ax@Ay@Az
dot=lambda n,Ms: sum(ni*Mi for ni,Mi in zip(n,Ms))
eight=[I4]+A+R+[w]                       # 1 | three runs | three turns | all three runs
sixteen=eight+[T@M for M in eight]
comp=lambda M,basis: np.array([np.trace(B.T@M)/4 for B in basis])     # the parts of M on a list of products (they are orthogonal)
rng=np.random.default_rng(11)
unit=lambda: (lambda v: v/np.linalg.norm(v))(rng.normal(size=3))

# 1 --- the eight products of runs, sorted by how many runs make them
check("1 the eight: 1 (no run); A_k, square +1 (one run: a plane that holds time); R, square -1 (two runs: a plane of space); w, square -1 (three runs). "
      "w is a plane that holds time times the plane of space across it: w = A_x R_yz = A_y R_zx = A_z R_xy. The eight are independent",
      all(np.allclose(M@M,I4) for M in A) and all(np.allclose(M@M,-I4) for M in R) and np.allclose(w@w,-I4)
      and all(np.allclose(A[k]@R[k],w) for k in range(3)) and np.linalg.matrix_rank(np.array([M.ravel() for M in eight]))==8
      and np.linalg.matrix_rank(np.array([M.ravel() for M in sixteen]))==16)

# 2 --- one, two, three directions: a plane with time, an area of space, a volume of space (with time: the four-volume)
n1,n2,n3=unit(),unit(),unit()
P2=dot(n1,A)@dot(n2,A); P3=P2@dot(n3,A)
c2=comp(P2,eight); c3=comp(P3,eight)
vec3=(n2@n3)*n1-(n1@n3)*n2+(n1@n2)*n3
check("2 two directions leave a number and an area of space: (n1.A)(n2.A) = n1.n2 + (n1 x n2).R. Three leave runs and the four-volume, "
      "and its amount is the volume the three directions span: (n1.A)(n2.A)(n3.A) = (...).A + [n1.(n2 x n3)] w",
      np.allclose(c2,[n1@n2,0,0,0,*np.cross(n1,n2),0]) and np.allclose(c3,[0,*vec3,0,0,0,n1@np.cross(n2,n3)]))

# 3 --- the walker: a clock at rest, then run (IV.5b (D) 17). Which of the eight it uses
eta,phi=0.8,0.6
clock=np.cos(phi)*I4-np.sin(phi)*R[0]                                  # at rest: a number and the own plane (y,z)
run=lambda n: np.cosh(eta/2)*I4+np.sinh(eta/2)*dot(n,A)
cx=comp(run([1,0,0])@clock,eight); cy=comp(run([0,1,0])@clock,eight)
nz=lambda c: tuple(np.abs(c)>1e-12)
check("3 the walker at rest is a number and ONE area of space (its own plane), turning into each other. Run along the normal of that plane it has "
      "four parts: 1, R_yz, A_x and w (the plane (t,x) and the plane (y,z) share no direction: the four-volume is there). Run inside its own plane, "
      "along y: 1, R_yz, A_y, A_z, and no w",
      nz(comp(clock,eight))==(1,0,0,0,1,0,0,0) and nz(cx)==(1,1,0,0,1,0,0,1) and nz(cy)==(1,0,1,1,1,0,0,0))

# 4 --- areas only (light's six numbers): one flat plane or not
d,s=rng.normal(size=3),rng.normal(size=3); B=dot(d,A)+dot(s,R)
check("4 six areas with no number and no four-volume, B = d.A + s.R: B B = (|d|^2 - |s|^2) + 2 (d.s) w. So the six are ONE flat plane exactly when d.s = 0, "
      "and otherwise two planes with no common direction, whose product is the four-volume",
      np.allclose(B@B,(d@d-s@s)*I4+2*(d@s)*w))

# 5 --- changes of direction: half the area swept on the sphere of directions
P=lambda n: 0.5*(I4+dot(n,A))                      # the half that goes up the line n (IV.5c (D) 5)
def excess(a,b,c):                                 # area of the triangle abc on the unit sphere, by its three angles (Girard), signed
    ang=lambda p,q,r: np.arccos(np.clip((np.cross(p,q)/np.linalg.norm(np.cross(p,q)))@(np.cross(p,r)/np.linalg.norm(np.cross(p,r))),-1,1))
    return np.sign(a@np.cross(b,c))*(ang(a,b,c)+ang(b,c,a)+ang(c,a,b)-np.pi)
good=True
for _ in range(200):
    a,b,c=unit(),unit(),unit(); X=P(a)@P(b)@P(c)@P(a)
    size=np.sqrt((1+a@b)*(1+b@c)*(1+c@a)/8); Om=excess(a,b,c)
    good&=np.allclose(X,size*(np.cos(Om/2)*I4+np.sin(Om/2)*w)@P(a),atol=1e-10)
ex,ey,ez=np.eye(3)
oct_=P(ex)@P(ey)@P(ez)@P(ex); full=P(ex)@P(ey)@P(-ex)@P(-ey)@P(ex)
check("5 a counter that goes up n1, then up n2, then up n3, then up n1 again comes back multiplied by cos(th12/2) cos(th23/2) cos(th31/2) and turned "
      "by HALF the area the three directions enclose on the sphere of directions, the turn being w (200 random triangles). On the lattice: x, y, z, x "
      "gives (1/sqrt 2)^3 and a turn of pi/4; x, y, -x, -y, x (once round) gives -1/4: once round is -1",
      good and np.allclose(oct_,(1/np.sqrt(2))**3*(np.cos(np.pi/4)*I4+np.sin(np.pi/4)*w)@P(ex)) and np.allclose(full,-0.25*P(ex)))

# 6 --- one forward path and one return path of the tick: the loop has six shadows, and they are all a field reads
def path(moves):                                   # moves: list of (sx,sy,sz); one tick = step x, step y, advance z, one unit of t. Order (t,x,y,z)
    p=[np.zeros(4)]
    for sx,sy,sz in moves:
        for mu,dv in ((1,sx),(2,sy),(3,sz),(0,1)):
            q=p[-1].copy(); q[mu]+=dv; p.append(q)
    return p
def loop(n,flat=False):
    mv=[(0 if flat else rng.choice([-1,1]),0 if flat else rng.choice([-1,1]),rng.choice([-1,1])) for _ in range(n)]
    back=[mv[i] for i in rng.permutation(n)]       # another path with the same end
    return path(mv)+path(back)[::-1][1:]
def shadows(p):
    S=np.zeros((4,4))
    for q,r in zip(p[:-1],p[1:]): S+=0.5*(np.outer(q,r)-np.outer(r,q))
    return S
F=rng.normal(size=(4,4)); F=F-F.T                  # a uniform field: F[0,k] the electric part, F[i,j] the magnetic part
C3=rng.normal(size=(4,4,4)); C2=rng.normal(size=(4,4))
pot1=lambda x: -0.5*F@x                            # one potential for it
dchi=lambda x: (C2+C2.T)@x+np.einsum('abc,b,c->a',C3,x,x)+np.einsum('bac,b,c->a',C3,x,x)+np.einsum('bca,b,c->a',C3,x,x)
pot2=lambda x: pot1(x)+dchi(x)                     # another potential for the same field
g,wg=np.polynomial.legendre.leggauss(4)
def round_(p,pot):
    tot=0.
    for q,r in zip(p[:-1],p[1:]):
        for gi,wi in zip(g,wg): tot+=0.5*wi*(pot(q+(r-q)*(gi+1)/2)@(r-q))
    return tot
good=True; wedge=[]; wedge_flat=[]; flat_only_tz=True
for _ in range(40):
    p=loop(6); S=shadows(p); read=sum(F[m,n]*S[m,n] for m in range(4) for n in range(m+1,4))
    good&=abs(round_(p,pot1)-read)<1e-9 and abs(round_(p,pot2)-read)<1e-9
    wedge.append(S[0,1]*S[2,3]+S[0,2]*S[3,1]+S[0,3]*S[1,2])
    q=loop(6,flat=True); Sq=shadows(q); Sq2=Sq.copy(); Sq2[0,3]=Sq2[3,0]=0
    flat_only_tz&=np.allclose(Sq2,0); wedge_flat.append(Sq[0,1]*Sq[2,3]+Sq[0,2]*Sq[3,1]+Sq[0,3]*Sq[1,2])
check("6 a forward path and a return path of the tick close a loop. Its area has six shadows, on (t,x), (t,y), (t,z), (y,z), (z,x), (x,y); the turn a "
      "uniform field gives round the loop is the sum of field part times shadow, whatever potential is used (40 pairs of paths of 6 ticks, two "
      "potentials). With no sideways steps only the shadow on (t,z) is there: 1+1",
      good and flat_only_tz)
check("7 the four-volume of a loop is shadow(t,x) shadow(y,z) + shadow(t,y) shadow(z,x) + shadow(t,z) shadow(x,y): zero for every 1+1 loop, "
      "not zero for most 3+1 loops (%d of 40 here): those loops are not flat"%sum(abs(x)>1e-12 for x in wedge),
      np.allclose(wedge_flat,0) and sum(abs(x)>1e-12 for x in wedge)>20)

# 8 --- from one event to another: only the plane through the two events
a,c,k,t,r=1.1,1.0,2.3,0.9,1.7; om=np.sqrt(c*c*k*k+a*a); xh=unit()
mu,wmu=np.polynomial.legendre.leggauss(48); ph=np.linspace(0,2*np.pi,96,endpoint=False)
K=np.zeros((4,4))
for m,wm in zip(mu,wmu):
    for f in ph:
        kh=np.array([np.sqrt(1-m*m)*np.cos(f),np.sqrt(1-m*m)*np.sin(f),m]); arg=k*r*(kh@xh)
        # the wave cos(k.x) + JJ sin(k.x) through exp(tG), G = -ck (kh.A) JJ + a T; the terms odd in kh drop out and no JJ is left
        K+=wm*(2*np.pi/96)*(np.cos(arg)*(np.cos(om*t)*I4+a*np.sin(om*t)/om*T)+np.sin(arg)*c*k*np.sin(om*t)/om*dot(kh,A))
cK=comp(K,sixteen); Aparts=cK[1:4]
others=np.delete(cK,[0,1,2,3,8])                   # everything but 1, the three A_k and T
xR=dot(xh,R); xA=dot(xh,A)
commutant=16-np.linalg.matrix_rank(np.vstack([np.kron(I4,M)-np.kron(M.T,I4) for M in (xA,T)]))
check("8 the walker's kernel from one event to another, all wave vectors of one size added: its matrix part is 1, the flip T and the ONE direction "
      "matrix of the line joining the two events, n.A. No turn, no w, no other direction. It commutes with the turn across that line, n.R. "
      "The matrices 1, n.A, T, (n.A)T are the two-counter walk of 1+1, and what commutes with them has %d parts: two copies"%commutant,
      np.allclose(others,0,atol=1e-9) and np.allclose(Aparts,(Aparts@xh)*xh,atol=1e-9) and abs(Aparts@xh)>1e-3 and abs(cK[8])>1e-3
      and np.allclose(K@xR,xR@K,atol=1e-9) and commutant==4)

# 9 --- what the two sets read together: sixteen numbers, of every size from a point to the four-volume
sym=[M for M in sixteen if np.allclose(M,M.T)]; asym=[M for M in sixteen if np.allclose(M,-M.T)]
def readings(u,v):
    q=lambda M: u@M@u+v@M@v                         # inside each set (M symmetric)
    x=lambda M: u@M@v                               # between the two sets (M antisymmetric)
    return dict(rho=q(I4),j=np.array([q(M) for M in A]),al=x(T),ga=x(T@w),chi=x(w),s=np.array([x(M) for M in R]),
                p=np.array([q(T@M) for M in A]),m=np.array([q(T@M) for M in R]))
inv=lambda d: np.array([d['al'],d['ga'],d['rho']**2-d['j']@d['j'],d['chi']**2-d['s']@d['s'],d['rho']*d['chi']-d['j']@d['s'],
                        d['p']@d['p']-d['m']@d['m'],d['p']@d['m']])
good=True; fierz=True
for _ in range(50):
    u,v=rng.normal(size=4),rng.normal(size=4); e1,th=rng.normal(),rng.normal()
    S=(np.cosh(e1/2)*I4+np.sinh(e1/2)*dot(unit(),A))@(np.cos(th/2)*I4+np.sin(th/2)*dot(unit(),R))     # a run and a turn, on both sets alike
    d0=readings(u,v); d1=readings(S@u,S@v); i0=inv(d0); good&=np.allclose(i0,inv(d1),atol=1e-8*(1+np.abs(i0).max()))
    fierz&=np.allclose(i0[2],4*(i0[0]**2+i0[1]**2)) and np.allclose(i0[3],-4*(i0[0]**2+i0[1]**2)/4) and abs(i0[4])<1e-9*(1+abs(i0[2]))
check("9 the sixteen products give sixteen readings of the two sets: %d inside each set (symmetric) and %d between the sets (antisymmetric). "
      "Sorted by what a run or a turn does to them: 1 number (u.Tv), 4 = a line (count and flow), 6 = an area (u.TA_k u + v.TA_k v, u.TR u + v.TR v), "
      "4 = a volume (u.w v and u.R v: the spin axis), 1 four-volume (u.Tw v). Each group keeps its own size under 50 random runs and turns"%(len(sym),len(asym)),
      good and len(sym)==10 and len(asym)==6)
check("10 the line and the volume have the same size and are at right angles: rho^2 - |j|^2 = 4 (al^2 + ga^2) = -4 (chi^2 - |s|^2), rho chi = j.s",
      fierz)
print("ALL PASS" if ok else "SOME FAILED")
