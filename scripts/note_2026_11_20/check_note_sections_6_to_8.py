"""Independent check of the note (19-20 Nov 2026), sections 6 to 8.  c = 1, one site = one tick.
"""
import numpy as np
from scipy.linalg import expm
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
def info(m): print("INFO  "+m)
rng=np.random.default_rng(2)
Gx=np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]],float); Gy=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,-1],[0,0,1,0]],float)
E=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0]],float); Z=np.zeros((4,4)); I4=np.eye(4); I8=np.eye(8)
A=[np.block([[Z,Gx],[-Gx,Z]]),np.block([[Z,Gy],[-Gy,Z]]),np.block([[I4,Z],[Z,-I4]])]; T=np.block([[Z,E],[E,Z]])
nm=['ft','fx','fy','fz','bt','bx','by','bz']; I=nm.index
def tick(Q,ah):                                    # composed tick, loss out: x, y, z, coin ; Q shape (8,L,L,L)
    for ax in range(3):
        Q=np.roll(np.einsum('ij,jxyz->ixyz',0.5*(I8+A[ax]),Q),1,axis=ax+1)+np.roll(np.einsum('ij,jxyz->ixyz',0.5*(I8-A[ax]),Q),-1,axis=ax+1)
    return np.einsum('ij,jxyz->ixyz',np.cos(ah)*I8+np.sin(ah)*T,Q)
# ---- 6.1 / 6.3 ----
g=[np.abs(0.5*(I8+A[k])).sum(0)[0]+np.abs(0.5*(I8-A[k])).sum(0)[0] for k in range(3)]
ok("6.1 sizes of the weights of one piece: x %.0f, y %.0f, z %.0f, coin cos+sin: growth 4(cos ah + sin ah) = %.2f at ah = 0.2"%(g[0],g[1],g[2],4*(np.cos(.2)+np.sin(.2))), g==[2,2,1] and abs(4*(np.cos(.2)+np.sin(.2))-4.715)<0.01)
L=31; o=L//2; xs=np.arange(L)-o; X,Y,Zc=np.meshgrid(xs,xs,xs,indexing='ij')
def centre(start,ah=0.2,ticks=(1,2,4,8,12)):
    Q=np.zeros((8,L,L,L))
    for n,v in start.items(): Q[I(n),o,o,o]=v
    Q/=np.sqrt((Q**2).sum()); out=[]
    for n in range(1,13):
        Q=tick(Q,ah)
        if n in ticks: d=(Q**2).sum(0); out.append((d*X).sum()/d.sum())
    return np.round(out,2)
c_rest=centre({'ft':1,'bt':1}); c_opp=centre({'ft':1,'by':-1}); c_same=centre({'ft':1,'by':1})
ok("6.3 centre of the record along x (weight Q^2, point start, ah = 0.2) at ticks 1, 2, 4, 8, 12: at rest %s; f_t, b_y opposite signs %s; same sign: minus those: %s"
   %(c_rest,c_opp,np.allclose(c_same,-c_opp)), np.allclose(c_rest,0) and c_opp[0]==1.0 and np.allclose(c_same,-c_opp))
info("6.3 NOT REPRODUCED: the note's row for f_t, b_y opposite signs is +1.00 +1.81 +2.09 +1.41 +2.92; mine agrees at tick 1 only (%s). The note does not say how the centre is weighted or how wide the start is."%c_opp)
# ---- 6.5 ----
Xv=rng.normal(size=8); m=np.array([Xv@M@Xv for M in A])/(Xv@Xv)
P=0.5*(I8+A[0]); Xs=P@rng.normal(size=8); ms=np.array([Xs@M@Xs for M in A])/(Xs@Xs)
ok("6.5 sum of <A_k>^2 = %.3f <= 1 on a random column; on a column with A_x X = X the means are %s"%(m@m,np.round(ms,12)), m@m<=1 and np.allclose(ms,[1,0,0]))
# ---- 6.6 the axis ----
# back to (u,v): X = (u1..u4,v1..v4); y = R X
rows=[(0,1),(4,1),(7,1),(3,-1),(6,-1),(2,1),(1,-1),(5,-1)]; R=np.zeros((8,8))
for r_,(j_,s_) in enumerate(rows): R[r_,j_]=s_
Jm=R@np.block([[Z,-I4],[I4,Z]])@R.T                     # the master's J (IV.5a): u_j -> v_j, v_j -> -u_j
rot=[A[1]@A[2],A[2]@A[0],A[0]@A[1]]                     # planes (y,z), (z,x), (x,y): across x, y, z
Sig=[Jm@r_ for r_ in rot]
props=all(np.allclose(S_,S_.T) and np.allclose(S_@S_,I8) and np.allclose(S_@T,T@S_) for S_ in Sig)
st=np.zeros(8); st[I('ft')]=1; st[I('bt')]=1; st/=np.linalg.norm(st)
vals=np.array([st@S_@st for S_ in Sig])
ok("6.6 sorting matrices J x (rotation across k): symmetric, square 1, commute with the flip: %s; on the start f_t = b_t, with the master's J: (%+.0f, %+.0f, %+.0f)  [note: (-1, 0, 0), sign convention flagged]"
   %(props,*vals), props and np.allclose(np.abs(vals),[1,0,0]))
# circulation: positive-energy part of a rest Gaussian, flow against (1/2a) curl(rho s)
def circulation(sig,a=1.0,Lg=48,box=None):
    box=box or 12*sig; x1=(np.arange(Lg)-Lg//2)*box/Lg; Xg,Yg,Zg=np.meshgrid(x1,x1,x1,indexing='ij'); k1=2*np.pi*np.fft.fftfreq(Lg,d=box/Lg)
    KX,KY,KZ=np.meshgrid(k1,k1,k1,indexing='ij'); kk=[KX,KY,KZ]
    y0=np.zeros((8,Lg,Lg,Lg)); env=np.exp(-(Xg**2+Yg**2+Zg**2)/(4*sig**2)); y0[I('ft')]=env; y0[I('bt')]=env
    yk=np.stack([np.fft.fftn(c_) for c_ in y0])
    # lines: d_t y = -A.grad y + a T y -> on a mode G = -i k.A + a T, G^2 = -w^2. One sign of energy: (1 + s J G / w)/2, J the own turn (commutes with G)
    w=np.sqrt(a*a+KX**2+KY**2+KZ**2)
    Gy_=-1j*sum(kk[j][None]*np.einsum('ij,jxyz->ixyz',A[j],yk) for j in range(3))+a*np.einsum('ij,jxyz->ixyz',T,yk)
    out={}
    for s in (1,-1):
        proj=0.5*(yk+s*np.einsum('ij,jxyz->ixyz',Jm,Gy_)/w[None]); y=np.stack([np.fft.ifftn(c_) for c_ in proj]).real
        rho=(y*y).sum(0); jf=np.array([np.einsum('ixyz,ij,jxyz->xyz',y,A[k],y) for k in range(3)])
        sv=np.array([np.einsum('ixyz,ij,jxyz->xyz',y,Sig[k],y) for k in range(3)])       # rho s
        d=box/Lg; gr=lambda F,ax: (np.roll(F,-1,axis=ax)-np.roll(F,1,axis=ax))/(2*d)
        curl=np.array([gr(sv[2],1)-gr(sv[1],2),gr(sv[0],2)-gr(sv[2],0),gr(sv[1],0)-gr(sv[0],1)])/(2*a)
        num=np.sqrt((jf**2).sum()); best=min((np.sqrt(((jf-q*curl)**2).sum())/num,q) for q in (1,-1))
        out[s]=(best[0],best[1],np.abs(jf.sum((1,2,3))).max()/np.abs(jf).sum(),np.sqrt((jf[0]**2).sum())/num)
    return out
r4=circulation(4.0); r8=circulation(8.0)
info("6.6 one sign of energy, rest Gaussian (width in units of 1/a): |j - q (1/2a) curl(rho s)| / |j|: width 4: %.3f (q = %+d), width 8: %.3f (q = %+d); other sign of energy: %.3f (q = %+d)"
     %(r4[1][0],r4[1][1],r8[1][0],r8[1][1],r8[-1][0],r8[-1][1]))
ok("6.6 j = +-(c^2/2a) curl(rho s) for a cloud at rest: holds, better for a wider cloud; net flow %.0e of the total; flow along the axis %.1e of the total"
   %(r8[1][2],r8[1][3]), r8[1][0]<r4[1][0]<0.2 and r8[1][2]<1e-10 and r8[1][3]<1e-6)
# ---- 7.2 walk against Dirac, as amounts ----
def lattice_vs_dirac(wd,ah,ticks,Lg):
    x1=np.arange(Lg)-Lg//2; Xg,Yg,Zg=np.meshgrid(x1,x1,x1,indexing='ij'); env=np.exp(-(Xg**2+Yg**2+Zg**2)/(2*wd**2))
    y0=np.zeros((8,Lg,Lg,Lg)); y0[I('ft')]=env; y0[I('bt')]=env; y0/=np.sqrt((y0**2).sum())
    k1=2*np.pi*np.fft.fftfreq(Lg); KX,KY,KZ=np.meshgrid(k1,k1,k1,indexing='ij'); w=np.sqrt(ah*ah+KX**2+KY**2+KZ**2)
    yk=np.stack([np.fft.fftn(c_) for c_ in y0]); Gy_=-1j*sum([KX,KY,KZ][j][None]*np.einsum('ij,jxyz->ixyz',A[j],yk) for j in range(3))+ah*np.einsum('ij,jxyz->ixyz',T,yk)
    yc=np.stack([np.fft.ifftn(c_) for c_ in (np.cos(w*ticks)[None]*yk+(np.sin(w*ticks)/w)[None]*Gy_)]).real
    Q=y0.copy()
    for n in range(ticks): Q=tick(Q,ah)
    rr=np.sqrt(Xg**2+Yg**2+Zg**2); out=lambda q: (q*q).sum(0)[rr>ticks+2*wd].sum()/(q*q).sum()
    return np.sqrt(((Q-yc)**2).sum()), out(Q), out(yc), np.abs(Q).sum()/np.abs(y0).sum(), np.abs(yc).sum()/np.abs(y0).sum()
r1=lattice_vs_dirac(2,0.2,16,64); r2=lattice_vs_dirac(4,0.1,32,104)
info("7.2 width 2, ah 0.2, 16 ticks: distance %.3f, outside ct+2w: lattice %.2f %%, Dirac %.2f %%, sizes over start %.2f, %.2f   [note: 0.931, 5.09, 1.43, 15.39, 12.86]"%(r1[0],100*r1[1],100*r1[2],r1[3],r1[4]))
info("7.2 width 4, ah 0.1, 32 ticks: distance %.3f, outside: %.2f %%, %.2f %%, sizes %.2f, %.2f   [note: 0.542, 2.88, 1.40, 14.83, 12.86]"%(r2[0],100*r2[1],100*r2[2],r2[3],r2[4]))
ok("7.2 the distance to Dirac falls as the tick is halved (%.3f -> %.3f, ratio %.2f) and the number of walkers alive stays bounded (%.2f -> %.2f)"
   %(r1[0],r2[0],r1[0]/r2[0],r1[3],r2[3]), 1.5<r1[0]/r2[0]<2.2 and r2[3]<r1[3]*1.05)
# ---- 8.1 uncertainty, 1+1 ----
Ng=4096; Lx=400.0; x=(np.arange(Ng)-Ng//2)*Lx/Ng; dx=Lx/Ng; a=1.0; A2=np.diag([1.,-1]); T2=np.array([[0,1],[-1,0.]])
def col(kind):
    if kind=='gauss': s=3.0; Q=np.array([np.exp(-x**2/(4*s*s)),0*x])
    if kind=='wound': s=3.0; Q=np.exp(-x**2/(4*s*s))*np.array([np.cos(0.7*x),np.sin(0.7*x)])
    if kind=='two':   Q=np.array([np.exp(-(x-6)**2/8)+np.exp(-(x+6)**2/8),0.5*np.exp(-x**2/3)*np.sin(x)])
    if kind=='chirp': Q=np.exp(-x**2/50)*np.array([np.cos(0.05*x**2),np.sin(0.05*x**2)])
    return Q/np.sqrt((Q**2).sum()*dx)
res={}
for kind in ('gauss','wound','two','chirp'):
    Q=col(kind); kf=2*np.pi*np.fft.fftfreq(Ng,d=dx); dQ=np.fft.ifft(1j*kf*np.fft.fft(Q,axis=1),axis=1).real; dtQ=-(A2@dQ)+a*(T2@Q)
    lhs=(dtQ**2).sum()*dx; rhs=(dQ**2).sum()*dx+a*a; cross=(np.einsum('ix,ij,jx->x',dQ,A2@T2,Q)).sum()*dx
    rho=(Q**2).sum(0); n=Q/np.sqrt(np.maximum(rho,1e-300)); wind=(Q[0]*dQ[1]-Q[1]*dQ[0])      # rho * phi'
    p2=(dQ**2).sum()*dx; pm=wind.sum()*dx; drho=2*(Q*dQ).sum(0); msk=rho>1e-200; size_part=(drho[msk]**2/(4*rho[msk])).sum()*dx
    wind_part=((wind[msk]**2)/rho[msk]).sum()*dx
    xm=(x*rho).sum()*dx; Dx=np.sqrt(((x-xm)**2*rho).sum()*dx); Dp=np.sqrt(p2-pm**2)
    res[kind]=(abs(lhs-rhs),abs(cross),abs(p2-size_part-wind_part)/p2,Dp**2-size_part,Dx*Dp)
ok("8.1 U2: int|d_t Q|^2 = int|d_x Q|^2 + a^2 (cross term %.0e); U3: |d_x Q|^2 = sizes + winding (%.0e); Delta p^2 >= sizes part (min margin %.2e); "
   "Delta x Delta p = %.6f (Gaussian), %.2f, %.2f, %.2f"%(max(r[1] for r in res.values()),max(r[2] for r in res.values()),min(r[3] for r in res.values()),
   res['gauss'][4],res['wound'][4],res['two'][4],res['chirp'][4]),
   max(r[0] for r in res.values())<1e-9 and max(r[1] for r in res.values())<1e-9 and max(r[2] for r in res.values())<1e-9 and min(r[3] for r in res.values())>-1e-9
   and abs(res['gauss'][4]-0.5)<1e-9 and min(res[k_][4] for k_ in ('wound','two','chirp'))>0.5-1e-9)
# U1: run clock in 1+1 on four detectors is not needed; check E, p of the run clock on the 2 counters via the lines
eta=0.6; tt,xx=0.37,-1.2; tau=lambda t,x_: t*np.cosh(eta)-x_*np.sinh(eta)
# ---- 8.2 lattice relation and the single absorber ----
th=0.1; k=np.linspace(0.01,1.5,7); om=np.arccos(np.cos(th)*np.cos(k)); v=np.cos(th)*np.sin(k)/np.sin(om)
ok("8.2 lattice: with cos w = cos(theta) cos k and v = dw/dk, sin k = tan(theta) v / sqrt(1 - v^2): %.0e"%np.abs(np.sin(k)-np.tan(th)*v/np.sqrt(1-v*v)).max(), np.abs(np.sin(k)-np.tan(th)*v/np.sqrt(1-v*v)).max()<1e-12)
for thx in (0.05,0.1,0.2):
    kk_=np.linspace(-np.pi,np.pi,200001); row=[]
    for wd in (5,10,20,40,80):
        wgt=np.exp(-kk_**2*wd**2); omx=np.arccos(np.cos(thx)*np.cos(kk_)); vv=np.cos(thx)*np.sin(kk_)/np.sin(omx); row.append(np.sqrt((wgt*vv**2).sum()/wgt.sum()))
    info("8.2 A: spread of speed for widths 5..80 at theta = %.2f: %s   [note: 0.6725 0.4908 0.3067 0.1689 0.0874]"%(thx,np.round(row,4)))
def absorb_share(eta,th=0.2,wd=120):
    Ls=int(16*wd+8*wd/np.tanh(eta))+200; Ls+=Ls%2
    xs_=np.arange(Ls)-Ls//2; kq=np.arcsin(np.tan(th)*np.sinh(eta))            # sin k = tan(theta) sinh(eta)
    # packet of one sign of energy moving right: eigenvector of the tick on mode k
    U=lambda q: np.array([[np.cos(th)*np.exp(-1j*q),np.sin(th)*np.exp(1j*q)],[-np.sin(th)*np.exp(-1j*q),np.cos(th)*np.exp(1j*q)]])
    wv,vec=np.linalg.eig(U(kq)); om=-np.angle(wv); i=np.argmax(om) ; e=vec[:,i]
    env=np.exp(-(xs_+6*wd)**2/(4*wd**2)); Q=np.array([e[0]*env*np.exp(1j*kq*xs_),e[1]*env*np.exp(1j*kq*xs_)]); Q/=np.sqrt((np.abs(Q)**2).sum())
    v=np.tanh(eta); steps=int(14*wd/v)
    for n in range(steps):
        F=np.roll(Q[0],1); B=np.roll(Q[1],-1); Q=np.array([np.cos(th)*F+np.sin(th)*B,-np.sin(th)*F+np.cos(th)*B]); Q[:,Ls//2]=0
    return 1-(np.abs(Q)**2).sum()
sh=[(np.tanh(e_),absorb_share(e_),1-np.exp(-2*e_)) for e_ in (np.arctanh(0.195),np.arctanh(0.446),np.arctanh(0.705),np.arctanh(0.893))]
info("8.2 C: one absorber left on, share that clicks at v = 0.195, 0.446, 0.705, 0.893: measured, packet 24 mass-lengths wide %s; 1 - e^{-2 eta} = %s   [note: 0.319 0.615 0.827 0.943]"
     %(np.round([s[1] for s in sh],3),np.round([s[2] for s in sh],3)))
# a sharp momentum: the wave of one sign of energy has B/F = -tanh-like ratio; with nothing leaving the absorber site the reflected size is e^{-eta}
thx=0.05; e_=0.6; kq=np.arcsin(np.tan(thx)*np.sinh(e_)); Uq=lambda q: np.array([[np.cos(thx)*np.exp(-1j*q),np.sin(thx)*np.exp(1j*q)],[-np.sin(thx)*np.exp(-1j*q),np.cos(thx)*np.exp(1j*q)]])
def branch(q):
    wv,vec=np.linalg.eig(Uq(q)); i=np.argmax(-np.angle(wv)); return vec[:,i]
ein,eref=branch(kq),branch(-kq); r_=-ein[1]/eref[1]*np.exp(1j*0)        # nothing comes out of the absorber towards the walker: B_in + r B_ref = 0 there (up to a phase of one site)
ok("8.2 C: the click share tends to 1 - e^{-2 eta} for a sharp momentum (gap %.3f at 24 mass-lengths, note's own gap 0.007); plane wave: |r|^2 = %.5f, e^{-2 eta} = %.5f at theta = 0.05"
   %(max(abs(s[1]-s[2]) for s in sh),abs(r_)**2,np.exp(-2*e_)), max(abs(s[1]-s[2]) for s in sh)<0.006 and abs(abs(r_)**2-np.exp(-2*e_))<0.02)
print("\nALL PASS" if not fails else "\nFAILED %d: %s"%(len(fails),[f[:50] for f in fails]))
