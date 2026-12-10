"""IV.5c in the names f_0, f_x, f_y, f_xy | b_0, b_x, b_y, b_xy: every formula of the rewritten (C)-(G),
typed here by hand as it stands in the text, and compared with the matrices of IV.5a (17) on a random lattice.
 1. (5): N = T8 - A8_z = [[-Az, Az], [-Az, Az]], N^2 = 0; the coin with the loss in is 1 + ah N
 2. (6) with the table of pairs and signs: step along x and along y, against (1/2)(1+A)(x-) + (1/2)(1-A)(x+)
 3. (7) with the table of pairs (U, D): coin, loss out (cos, sin) against exp(ah T8), loss in against 1 + ah N
 4. (8): the eight brackets against 1 - sx A8_x - sy A8_y + sx sy A8_y A8_x
 5. (9): the eight composed lines against (1 + ah N) S_z S_y S_x on a random periodic lattice
 6. (E) 6: with the loss out the composed tick keeps the count exactly
 7. (10): the eight step equations against (1 + ah N) S_z Y - (1/2) A8_x [Y(x+) - Y(x-)] - (1/2) A8_y [Y(y+) - Y(y-)],
    and that operator against the lines: on a smooth mode the error per tick is of order h^2
 8. growth of (10) as ah -> 0: sqrt(1 + sin^2 kx + sin^2 ky), the most sqrt(3)
 9. (G) 9: nothing sideways: each pair (U, D) obeys the 1+1 rule (4) as written, no change of sign
10. (G) 10: with U = (f_0, b_x, b_y, f_xy), D = (b_0, f_x, f_y, b_xy) the lines are
    d_t U = -c d_z U - c (Ax d_x + Ay d_y) D + a D,  d_t D = +c d_z D - c (Ax d_x + Ay d_y) U - a U;
    the sideways matrix of the evolution in z has square -1; the coin of the evolution in z is a (S - 1)
"""
import numpy as np
from scipy.linalg import expm
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float)
Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); Z=np.zeros((4,4)); I8=np.eye(8)
A8x=np.block([[Ax,Z],[Z,Ax]]); A8y=np.block([[Ay,Z],[Z,Ay]]); A8z=np.block([[Az,Z],[Z,-Az]]); T8=np.block([[Z,Az],[-Az,Z]])
names=["f0","fx","fy","fxy","b0","bx","by","bxy"]; ix={n:i for i,n in enumerate(names)}
ok=True
def say(n,c,msg):
    global ok; ok&=bool(c); print(("PASS " if c else "FAIL ")+str(n)+" "+msg)
# 1
N=T8-A8z
say(1,np.allclose(N,np.block([[-Az,Az],[-Az,Az]])) and np.allclose(N@N,0),"(5): N = [[-Az,Az],[-Az,Az]], N^2 = 0")
# 2  pairs (G,H,s) typed from the text
px=[("f0","fx",1),("fy","fxy",-1),("b0","bx",1),("by","bxy",-1)]
py=[("f0","fy",1),("fx","fxy",1),("b0","by",1),("bx","bxy",1)]
def step_from_pairs(pairs):
    M_minus=np.zeros((8,8)); M_plus=np.zeros((8,8))   # coefficient matrices of Y(x-) and Y(x+)
    for G,H,s in pairs:
        g,h=ix[G],ix[H]
        M_minus[g,g]+=.5; M_minus[g,h]+=.5*s; M_plus[g,g]+=.5; M_plus[g,h]-=.5*s        # G <- 1/2[G+sH](x-) + 1/2[G-sH](x+)
        M_minus[h,g]+=.5*s; M_minus[h,h]+=.5; M_plus[h,g]-=.5*s; M_plus[h,h]+=.5       # H <- s/2[G+sH](x-) - s/2[G-sH](x+)
    return M_minus,M_plus
c=True
for pairs,A in ((px,A8x),(py,A8y)):
    Mm,Mp=step_from_pairs(pairs); c&=np.allclose(Mm,.5*(I8+A)) and np.allclose(Mp,.5*(I8-A))
say(2,c,"(6) with the pairs and signs of the table, along x and along y")
# 3  coin pairs (U,D)
pc=[("f0","b0"),("bx","fx"),("by","fy"),("fxy","bxy")]
ah=0.23; Cout=np.zeros((8,8)); Cin=np.zeros((8,8))
for U,D in pc:
    u,d=ix[U],ix[D]
    Cout[u,u]=np.cos(ah); Cout[u,d]=np.sin(ah); Cout[d,u]=-np.sin(ah); Cout[d,d]=np.cos(ah)
    Cin[u,u]=1-ah; Cin[u,d]=ah; Cin[d,u]=-ah; Cin[d,d]=1+ah
expT=np.cos(ah)*I8+np.sin(ah)*T8
say(3,np.allclose(Cout,expT) and np.allclose(Cin,I8+ah*N) and np.allclose(T8@T8,-I8),"(7): coin on the pairs (U,D), loss out = exp(ah T), loss in = 1 + ah N")
# 4  brackets typed from the text: W[name] = list of (coefficient kind, counter): kinds '1','sx','sy','sxsy' with sign
def brackets(r):
    a=lambda k:r+k
    return {a("0"):[(+1,"1",a("0")),(-1,"sx",a("x")),(-1,"sy",a("y")),(-1,"sxsy",a("xy"))],
            a("x"):[(+1,"1",a("x")),(-1,"sx",a("0")),(-1,"sy",a("xy")),(-1,"sxsy",a("y"))],
            a("y"):[(+1,"1",a("y")),(+1,"sx",a("xy")),(-1,"sy",a("0")),(+1,"sxsy",a("x"))],
            a("xy"):[(+1,"1",a("xy")),(+1,"sx",a("y")),(-1,"sy",a("x")),(+1,"sxsy",a("0"))]}
W={**brackets("f"),**brackets("b")}
def Wmat(sx,sy):
    M=np.zeros((8,8))
    for n,terms in W.items():
        for sg,kind,m in terms:
            M[ix[n],ix[m]]+=sg*{"1":1,"sx":sx,"sy":sy,"sxsy":sx*sy}[kind]
    return M
c=all(np.allclose(Wmat(sx,sy),I8-sx*A8x-sy*A8y+sx*sy*A8y@A8x) for sx in(1,-1) for sy in(1,-1))
say(4,c,"(8): the eight brackets")
# lattice
L=6; rng=np.random.default_rng(5); Y=rng.normal(size=(8,L,L,L))        # axes: counter, x, y, z
def sh(F,ax,k): return np.roll(F,-k,axis=ax)                              # sh(F,ax,+1)(x) = F(x+1)
def app(M,F): return np.einsum("ij,j...->i...",M,F)
def Sx(F,A,ax): return app(.5*(I8+A),sh(F,ax,-1))+app(.5*(I8-A),sh(F,ax,+1))
Pup=np.diag([1.,0,0,1,0,1,1,0]); Pdn=I8-Pup                                # up z: f0, fxy, bx, by
say("4b",np.allclose(Pup-Pdn,A8z),"the counters that go up z are f_0, f_xy, b_x, b_y (A8_z = +1 on them)")
def Sz(F): return app(Pup,sh(F,3,-1))+app(Pdn,sh(F,3,+1))
# 5 composed lines typed from the text
up={"f0":"b0","bx":"fx","by":"fy","fxy":"bxy"}      # U: partner D
def composed(Y,ah):
    out=np.zeros_like(Y)
    for sx in(1,-1):
        for sy in(1,-1):
            Wv=app(Wmat(sx,sy),sh(sh(Y,1,sx),2,sy))           # bracket read at the corner (x+sx, y+sy)
            for U,D in up.items():
                u,d=ix[U],ix[D]
                out[u]+=.25*((1-ah)*sh(Wv[u],2,-1)+ah*sh(Wv[d],2,+1))     # U: (1-ah) W_U(z-) + ah W_D(z+)
                out[d]+=.25*((1+ah)*sh(Wv[d],2,+1)-ah*sh(Wv[u],2,-1))     # D: (1+ah) W_D(z+) - ah W_U(z-)
    return out
prod=app(I8+ah*N,Sz(Sx(Sx(Y,A8x,1),A8y,2)))
e=np.abs(composed(Y,ah)-prod).max(); say(5,e<1e-13,"(9) = (1 + ah N) S_z S_y S_x on a random lattice, max difference %.1e"%e)
# 6
out=app(expT,Sz(Sx(Sx(Y,A8x,1),A8y,2))); e=abs((out**2).sum()/(Y**2).sum()-1); say(6,e<1e-13,"loss out: the composed tick keeps the count, %.1e"%e)
# 7 step equations typed from the text: (own coefficient, own side, partner sign, partner, [x-difference sign, counter], [y-difference sign, counter])
eqs={"f0":("up","b0",(-1,"fx"),(-1,"fy")),"fx":("dn","bx",(-1,"f0"),(-1,"fxy")),"fy":("dn","by",(+1,"fxy"),(-1,"f0")),"fxy":("up","bxy",(+1,"fy"),(-1,"fx")),
     "b0":("dn","f0",(-1,"bx"),(-1,"by")),"bx":("up","fx",(-1,"b0"),(-1,"bxy")),"by":("up","fy",(+1,"bxy"),(-1,"b0")),"bxy":("dn","fxy",(+1,"by"),(-1,"bx"))}
def stepeq(Y,ah):
    out=np.zeros_like(Y)
    for n,(kind,par,(sgx,cx),(sgy,cy)) in eqs.items():
        g=Y[ix[n]]; p=Y[ix[par]]
        if kind=="up": own=(1-ah)*sh(g,2,-1)+ah*sh(p,2,+1)        # (1-ah) g(z-) + ah partner(z+)
        else:          own=(1+ah)*sh(g,2,+1)-ah*sh(p,2,-1)        # (1+ah) g(z+) - ah partner(z-)
        dx=Y[ix[cx]]; dy=Y[ix[cy]]
        out[ix[n]]=own+sgx*.5*(sh(dx,0,1)-sh(dx,0,-1))+sgy*.5*(sh(dy,1,1)-sh(dy,1,-1))
    return out
def stepop(Y,ah): return app(I8+ah*N,Sz(Y))-.5*app(A8x,sh(Y,1,1)-sh(Y,1,-1))-.5*app(A8y,sh(Y,2,1)-sh(Y,2,-1))
e=np.abs(stepeq(Y,ah)-stepop(Y,ah)).max()
# against the lines, with the loss in: d_t P = [-c A.grad + a N] P ; smooth mode, c = 1, site = h
def err(h):
    k=np.array([0.3,-0.2,0.5]); r0=np.random.default_rng(1); P0=r0.normal(size=8)+1j*r0.normal(size=8); a=0.7   # the same start for every h
    Lop=-1j*(k[0]*A8x+k[1]*A8y+k[2]*A8z)+a*N
    exact=expm(Lop*h)@P0        # expm, not an eigen-decomposition: a N is nilpotent and Lop can be near-defective
    px_,py_,pz_=np.exp(1j*k[0]*h),np.exp(1j*k[1]*h),np.exp(1j*k[2]*h)
    Szk=Pup/pz_+Pdn*pz_
    one=(I8+a*h*N)@Szk@P0-.5*(px_-1/px_)*A8x@P0-.5*(py_-1/py_)*A8y@P0
    return np.abs(one-exact).max()
r=err(1e-2)/err(5e-3)
say(7,e<1e-13 and 3.9<r<4.1,"(10) as typed = coin.advance plus centred sideways differences (%.1e); one tick against the lines: error ratio for h -> h/2 is %.2f (order h^2 per tick)"%(e,r))
# 8 growth
def growth(kx,ky,kz,ahv,trig=False):
    cn=(np.cos(ahv)*I8+np.sin(ahv)*T8) if trig else I8+ahv*T8
    M=cn@(Pup*np.exp(-1j*kz)+Pdn*np.exp(1j*kz))-1j*np.sin(kx)*A8x-1j*np.sin(ky)*A8y
    return np.abs(np.linalg.eigvals(M)).max()
g=max(abs(growth(kx,ky,kz,1e-9)-np.sqrt(1+np.sin(kx)**2+np.sin(ky)**2)) for kx,ky,kz in rng.uniform(0,np.pi,size=(40,3)))
g3=growth(np.pi/2,np.pi/2,0.3,1e-9); g4=growth(np.pi/2,np.pi/2,np.pi/2,0.2,True)
say(8,g<1e-6 and abs(g3-np.sqrt(3))<1e-6 and abs(g4-np.sqrt(3+2*np.sqrt(2)*np.sin(0.2)))<1e-9,"growth of (10): sqrt(1+sin^2kx+sin^2ky) as ah->0 (max dev %.1e), most sqrt 3; at ah=0.2: %.4f"%(g,g4))
# 9 nothing sideways: each pair obeys (4): P+(t+h,z) = (1-ah)P+(z-) + ah P-(z+), P-(t+h,z) = -ah P+(z-) + (1+ah) P-(z+)
Yz=np.broadcast_to(rng.normal(size=(8,1,1,L)),(8,L,L,L)).copy(); o=stepeq(Yz,ah); c=True
for U,D in pc:
    Pp,Pm=Yz[ix[U]],Yz[ix[D]]
    c&=np.allclose(o[ix[U]],(1-ah)*sh(Pp,2,-1)+ah*sh(Pm,2,+1)) and np.allclose(o[ix[D]],-ah*sh(Pp,2,-1)+(1+ah)*sh(Pm,2,+1))
say(9,c,"nothing sideways: (f_0,b_0), (b_x,f_x), (b_y,f_y), (f_xy,b_xy) each obey the 1+1 rule (4) as written")
# 10
Uo=[ix[n] for n in("f0","bx","by","fxy")]; Do=[ix[n] for n in("b0","fx","fy","bxy")]; order=Uo+Do; Pm=I8[order]
def blocks(M): Mp=Pm@M@Pm.T; return Mp[:4,:4],Mp[:4,4:],Mp[4:,:4],Mp[4:,4:]
c=True
for A8,A in ((A8x,Ax),(A8y,Ay)):
    uu,ud,du,dd=blocks(A8); c&=np.allclose(uu,0) and np.allclose(dd,0) and np.allclose(ud,A) and np.allclose(du,A)
uu,ud,du,dd=blocks(A8z); c&=np.allclose(uu,np.eye(4)) and np.allclose(dd,-np.eye(4)) and np.allclose(ud,0)
uu,ud,du,dd=blocks(T8); c&=np.allclose(ud,np.eye(4)) and np.allclose(du,-np.eye(4)) and np.allclose(uu,0) and np.allclose(dd,0)
Mx=np.block([[Z,-Ax],[Ax,Z]]); c&=np.allclose(Mx@Mx,-I8)
say(10,c,"in the order (U | D): A8_x = [[0,Ax],[Ax,0]], A8_y = [[0,Ay],[Ay,0]], A8_z = diag(1,-1), T8 = [[0,1],[-1,0]]; sideways matrix of the evolution in z has square -1")
print("ALL PASS" if ok else "SOME FAIL")
