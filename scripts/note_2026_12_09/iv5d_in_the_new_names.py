"""IV.5d in the names f_0, f_x, f_y, f_xy | b_0, b_x, b_y, b_xy (rows of IV.5a): the statements of the rewritten section, recomputed.
c = 1, one site = one tick.  Composed tick, loss out: step x, step y, advance z, coin.
 1. (A): sizes of the weights of one piece: 2, 2, 1, cos ah + sin ah; g = 4 (cos ah + sin ah)
 2. (B): the table of counters moving up / down each axis: each entry is an eigen-combination (+1 / -1) of that axis's matrix
 3. (C) 5: the walkers' cloud after 12 ticks is the product of three coin-toss walks, for three values of ah
 4. (C) 6: from one counter (f_0), 24 ticks at ah = 0.15: the signed part against the cloud, and its shrinking per tick
 5. (C) 7: every path of 3 ticks from f_0 (ah = 0.3): number of outward routes, event weight = Q^2, totals of the positive and negative pairs
 6. (C) 8: a start on f_0 alone: its paths reach all eight counters; uniform in space its flow is c rho cos(2at) along z; the start at rest
 7. (D): centre of Q^2 along x at ticks 1, 2, 4, 8, 12 for three starts
 8. (D) 10: sum of <A_k>^2 <= 1; a column with A_x X = X has <A_y> = <A_z> = 0
 9. (F): the sorting matrices; their values on the start at rest; the circulation formula for a cloud at rest
10. (E) 12, rows 1 and 2: lattice against the lines; the sum of sizes in the rows
11. (E) 12, last sentence: the spread along z of a packet on f_0, lattice against the lines
"""
import numpy as np, itertools, sys
from collections import defaultdict
from math import comb
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); Z=np.zeros((4,4)); I4=np.eye(4); I8=np.eye(8)
A=[np.block([[Ax,Z],[Z,Ax]]),np.block([[Ay,Z],[Z,Ay]]),np.block([[Az,Z],[Z,-Az]])]; T=np.block([[Z,Az],[-Az,Z]])
om=Ax@Ay@Az; Jm=np.block([[-om,Z],[Z,-om]])                 # the walker's own turn in the order (f|b), IV.5a (17)
nm=['f0','fx','fy','fxy','b0','bx','by','bxy']; I=nm.index
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
def info(m): print("INFO  "+m)
def coins(th): return [[(0.5*(I8+A[0]),(1,0,0)),(0.5*(I8-A[0]),(-1,0,0))],[(0.5*(I8+A[1]),(0,1,0)),(0.5*(I8-A[1]),(0,-1,0))],
                       [(0.5*(I8+A[2]),(0,0,1)),(0.5*(I8-A[2]),(0,0,-1))],[(np.cos(th)*I8+np.sin(th)*T,(0,0,0))]]
def apply(coin,f): return sum(np.roll(np.einsum('ij,jxyz->ixyz',M,f),s,axis=(1,2,3)) for M,s in coin)
def tick(Q,ah):
    for coin in coins(ah): Q=apply(coin,Q)
    return Q
def vec(d):
    v=np.zeros(8)
    for n,x in d.items(): v[I(n)]=x
    return v/np.linalg.norm(v)
REST=vec({'f0':1,'fx':-1,'by':1,'bxy':-1})                  # the walker at rest of IV.5a (C) 14 at t = 0
# 1
g=[sum(np.abs(M).sum(0) for M,_ in coin) for coin in coins(0.2)]
c1=all(np.ptp(x)<1e-12 for x in g) and np.allclose([x[0] for x in g],[2,2,1,np.cos(.2)+np.sin(.2)])
ok("1 sizes of the weights of one piece, the same from every counter: x %.0f, y %.0f, z %.0f, coin %.4f; g = %.3f at ah = 0.2"%(g[0][0],g[1][0],g[2][0],g[3][0],np.prod([x[0] for x in g])),c1)
# 2
tab={2:(["f0","fxy","bx","by"],["fx","fy","b0","bxy"]),
     0:([{"f0":1,"fx":1},{"fy":1,"fxy":-1},{"b0":1,"bx":1},{"by":1,"bxy":-1}],[{"f0":1,"fx":-1},{"fy":1,"fxy":1},{"b0":1,"bx":-1},{"by":1,"bxy":1}]),
     1:([{"f0":1,"fy":1},{"fx":1,"fxy":1},{"b0":1,"by":1},{"bx":1,"bxy":1}],[{"f0":1,"fy":-1},{"fx":1,"fxy":-1},{"b0":1,"by":-1},{"bx":1,"bxy":-1}])}
c2=True
for ax,(upl,dnl) in tab.items():
    for lst,ev in ((upl,1),(dnl,-1)):
        for e in lst:
            v=vec({e:1}) if isinstance(e,str) else vec(e); c2&=np.allclose(A[ax]@v,ev*v)
ok("2 table of (B): every entry moves up (+1) or down (-1) its axis",c2)
# 3
def cloud(th,N):
    L=2*N+3; o=L//2; P=np.zeros((8,L,L,L)); P[I('f0'),o,o,o]=1
    for n in range(N):
        for coin in coins(th):
            gg=sum(np.abs(M).sum(0) for M,_ in coin)[0]
            P=sum(np.roll(np.einsum('ij,jxyz->ixyz',np.abs(M),P),s,axis=(1,2,3)) for M,s in coin)/gg
    return P.sum(0)
N=12; b=np.zeros(2*N+3); o=N+1
for k in range(N+1): b[o+2*k-N]=comb(N,k)/2**N
prod=np.einsum('i,j,k->ijk',b,b,b); errs=[np.abs(cloud(th,N)-prod).max() for th in (0.05,0.15,0.6)]
ok("3 the cloud after 12 ticks = product of three coin-toss walks, ah = 0.05, 0.15, 0.6: max differences %.0e %.0e %.0e"%tuple(errs),max(errs)<1e-14)
# 4
def doubled(coin,fp,fm):
    gp=0; gm=0
    for M,s in coin:
        Mp,Mm=np.maximum(M,0),np.maximum(-M,0)
        gp=gp+np.roll(np.einsum('ij,jxyz->ixyz',Mp,fp)+np.einsum('ij,jxyz->ixyz',Mm,fm),s,axis=(1,2,3))
        gm=gm+np.roll(np.einsum('ij,jxyz->ixyz',Mm,fp)+np.einsum('ij,jxyz->ixyz',Mp,fm),s,axis=(1,2,3))
    gg=sum(np.abs(M).sum(0) for M,_ in coin)[0]
    return gp/gg,gm/gg
th=0.15; N=24; L=2*N+3; o=L//2; Pp=np.zeros((8,L,L,L)); Pp[I('f0'),o,o,o]=1; Pm=np.zeros_like(Pp); fr=[]
for n in range(N):
    for coin in coins(th): Pp,Pm=doubled(coin,Pp,Pm)
    fr.append(np.abs(Pp-Pm).sum())
shr=(fr[-1]/fr[11])**(1/12)
ok("4 from f_0, ah = 0.15: sum|P+ - P-| over the cloud after 24 ticks = %.1e; it shrinks by %.3f per tick (ticks 12 to 24); cloud total %.12f"%(fr[-1],shr,(Pp+Pm).sum()),fr[-1]<1e-12 and 0.2<shr<0.3)
# 5
th=0.3; N=3; cs=coins(th); back=[[(M.T,tuple(-s for s in sh)) for M,sh in coin] for coin in reversed(cs)]
def paths(start,coinlist,ticks):
    cur=[(start,1.0)]
    for _ in range(ticks):
        for coin in coinlist:
            nxt=[]
            for (c,x,y,z),w in cur:
                for M,s in coin:
                    for i in np.nonzero(M[:,c])[0]: nxt.append(((i,x+s[0],y+s[1],z+s[2]),w*M[i,c]))
            cur=nxt
    return cur
A0=(I('f0'),0,0,0); out=paths(A0,cs,N); byend=defaultdict(list)
for e,w in out: byend[e].append(w)
Qx={e:sum(ws) for e,ws in byend.items()}; spos=sneg=total=0.0; maxe=0
for X,ws in byend.items():
    rp=[w for e,w in paths(X,back,N) if e==A0]; W=np.outer(ws,rp); total+=W.sum(); maxe=max(maxe,abs(W.sum()-Qx[X]**2)); spos+=W[W>0].sum(); sneg+=W[W<0].sum()
ok("5 from f_0, 3 ticks, ah = 0.3: %d outward routes; event weight = Q^2 at every point and counter (%.0e), total %.12f; positive pairs %+.2f, negative pairs %+.2f"
   %(len(out),maxe,total,spos,sneg),len(out)==32768 and maxe<1e-13 and abs(total-1)<1e-12)
# 6
reach={I('f0')}
for _ in range(4):
    for coin in coins(0.2):
        reach|={i for c in list(reach) for M,_ in coin for i in np.nonzero(M[:,c])[0]}
a=0.7; ts=np.linspace(0,5,21); c6=True
for t in ts:
    y=(np.cos(a*t)*I8+np.sin(a*t)*T)@vec({'f0':1}); j=[y@M@y for M in A]; c6&=np.allclose(j,[0,0,np.cos(2*a*t)])
    y=(np.cos(a*t)*I8+np.sin(a*t)*T)@REST; c6&=np.allclose([y@M@y for M in A],0)
ok("6 a path from f_0 reaches %d counters; uniform start on f_0: flow c rho cos(2at) along z, none sideways; the start f_0 = -f_x = b_y = -b_xy has zero flow at all times"%len(reach),len(reach)==8 and c6)
# 7
L=31; o=L//2; xs=np.arange(L)-o; Xc,Yc,Zc=np.meshgrid(xs,xs,xs,indexing='ij')
def centre(v,ah=0.2,ticks=(1,2,4,8,12),axis=0):
    Q=np.zeros((8,L,L,L)); Q[:,o,o,o]=v/np.linalg.norm(v); outl=[]
    for n in range(1,13):
        Q=tick(Q,ah)
        if n in ticks: d=(Q**2).sum(0); outl.append((d*[Xc,Yc,Zc][axis]).sum()/d.sum())
    return np.round(outl,2)
c_rest=centre(REST); c_same=centre(vec({'f0':1,'fx':1})); c_opp=centre(vec({'f0':1,'fx':-1})); c_old=centre(vec({'f0':1,'fx':1,'by':1,'bxy':-1}))
info("7 centre along x at ticks 1, 2, 4, 8, 12: at rest %s; f_0 and f_x same sign %s; opposite signs %s; the state of version 61's second row (f_0+f_x+b_y-b_xy) %s"%(c_rest,c_same,c_opp,c_old))
ok("7 at rest the centre stays at 0; f_0, f_x with the same sign leaves up x at one site per tick at first; opposite signs is the mirror image",np.allclose(c_rest,0) and c_same[0]==1.0 and np.allclose(c_opp,-c_same))
# 8
rng=np.random.default_rng(2); Xv=rng.normal(size=8); m=np.array([Xv@M@Xv for M in A])/(Xv@Xv); Xs=0.5*(I8+A[0])@rng.normal(size=8); ms=np.array([Xs@M@Xs for M in A])/(Xs@Xs)
ok("8 sum of <A_k>^2 = %.3f <= 1 on a random column; on a column with A_x X = X the means are %s"%(m@m,np.round(ms,12)),m@m<=1 and np.allclose(ms,[1,0,0]))
# 9
rot=[A[1]@A[2],A[2]@A[0],A[0]@A[1]]; Sig=[Jm@r_ for r_ in rot]
props=all(np.allclose(S_,S_.T) and np.allclose(S_@S_,I8) and np.allclose(S_@T,T@S_) for S_ in Sig) and np.allclose(Jm@Jm,-I8) and all(np.allclose(Jm@M,M@Jm) for M in A+[T])
vals=np.array([REST@S_@REST for S_ in Sig])
ok("9a sorting matrices J x (turn across k): symmetric, square 1, commute with the flip: %s; on the start at rest: (%+.0f, %+.0f, %+.0f)"%(props,*vals),props and np.allclose(vals,[-1,0,0]))
def circulation(sig,a=1.0,Lg=48):
    box=12*sig; x1=(np.arange(Lg)-Lg//2)*box/Lg; Xg,Yg,Zg=np.meshgrid(x1,x1,x1,indexing='ij'); k1=2*np.pi*np.fft.fftfreq(Lg,d=box/Lg)
    KX,KY,KZ=np.meshgrid(k1,k1,k1,indexing='ij'); kk=[KX,KY,KZ]
    env=np.exp(-(Xg**2+Yg**2+Zg**2)/(4*sig**2)); y0=REST[:,None,None,None]*env[None]
    yk=np.stack([np.fft.fftn(c_) for c_ in y0]); w=np.sqrt(a*a+KX**2+KY**2+KZ**2)
    Gy_=-1j*sum(kk[j][None]*np.einsum('ij,jxyz->ixyz',A[j],yk) for j in range(3))+a*np.einsum('ij,jxyz->ixyz',T,yk)
    res={}
    for s in (1,-1):
        proj=0.5*(yk+s*np.einsum('ij,jxyz->ixyz',Jm,Gy_)/w[None]); y=np.stack([np.fft.ifftn(c_) for c_ in proj]).real
        jf=np.array([np.einsum('ixyz,ij,jxyz->xyz',y,A[k],y) for k in range(3)]); sv=np.array([np.einsum('ixyz,ij,jxyz->xyz',y,Sig[k],y) for k in range(3)])
        d=box/Lg; gr=lambda F,ax: (np.roll(F,-1,axis=ax)-np.roll(F,1,axis=ax))/(2*d)
        curl=np.array([gr(sv[2],1)-gr(sv[1],2),gr(sv[0],2)-gr(sv[2],0),gr(sv[1],0)-gr(sv[0],1)])/(2*a)
        num=np.sqrt((jf**2).sum()); best=min((np.sqrt(((jf-q*curl)**2).sum())/num,q) for q in (1,-1))
        res[s]=(best[0],best[1],np.abs(jf.sum((1,2,3))).max()/np.abs(jf).sum(),np.sqrt((jf[0]**2).sum())/num,(y**2).sum()/(y0**2).sum())
    return res
r4=circulation(4.0); r8=circulation(8.0); sgn=max(r8,key=lambda s:r8[s][4])
info("9b share of the start in each sign of energy (width 8): %.4f and %.4f"%(r8[1][4],r8[-1][4]))
ok("9b one sign of energy, Gaussian at rest: |j - q (1/2a) curl(X^T Sigma X)| / |j| = %.3f (width 4), %.3f (width 8), q = %+d; net flow %.0e, flow along the axis %.0e of the total"
   %(r4[sgn][0],r8[sgn][0],r8[sgn][1],r8[sgn][2],r8[sgn][3]),r8[sgn][0]<r4[sgn][0]<0.03 and r8[sgn][2]<1e-10 and r8[sgn][3]<1e-6)
# 10
def lattice_vs_lines(wd,ah,ticks,Lg):
    x1=np.arange(Lg)-Lg//2; Xg,Yg,Zg=np.meshgrid(x1,x1,x1,indexing='ij'); env=np.exp(-(Xg**2+Yg**2+Zg**2)/(2*wd**2))
    y0=REST[:,None,None,None]*env[None]; y0/=np.sqrt((y0**2).sum())
    k1=2*np.pi*np.fft.fftfreq(Lg); KX,KY,KZ=np.meshgrid(k1,k1,k1,indexing='ij'); w=np.sqrt(ah*ah+KX**2+KY**2+KZ**2)
    yk=np.stack([np.fft.fftn(c_) for c_ in y0]); Gy_=-1j*sum([KX,KY,KZ][j][None]*np.einsum('ij,jxyz->ixyz',A[j],yk) for j in range(3))+ah*np.einsum('ij,jxyz->ixyz',T,yk)
    yc=np.stack([np.fft.ifftn(c_) for c_ in (np.cos(w*ticks)[None]*yk+(np.sin(w*ticks)/w)[None]*Gy_)]).real
    Q=y0.copy()
    for n in range(ticks): Q=tick(Q,ah)
    rr=np.sqrt(Xg**2+Yg**2+Zg**2); outs=lambda q: (q*q).sum(0)[rr>ticks+2*wd].sum()/(q*q).sum()
    return np.sqrt(((Q-yc)**2).sum()),outs(Q),outs(yc),np.abs(Q).sum()/np.abs(y0).sum(),np.abs(yc).sum()/np.abs(y0).sum()
if "--fast" not in sys.argv:
    r1=lattice_vs_lines(2,0.2,16,64); r2=lattice_vs_lines(4,0.1,32,104)
    info("10 width 2, ah 0.2, 16 ticks: distance %.3f, outside ct+2w: lattice %.2f %%, lines %.2f %%, sum of sizes over start: lattice %.2f, lines %.2f"%(r1[0],100*r1[1],100*r1[2],r1[3],r1[4]))
    info("10 width 4, ah 0.1, 32 ticks: distance %.3f, outside: %.2f %%, %.2f %%, sizes %.2f, %.2f"%(r2[0],100*r2[1],100*r2[2],r2[3],r2[4]))
    ok("10 the distance to the lines falls as the tick is halved (%.3f -> %.3f) and the sum of sizes does not grow (%.2f -> %.2f)"%(r1[0],r2[0],r1[3],r2[3]),1.5<r1[0]/r2[0]<2.2 and r2[3]<r1[3]*1.05)
# 11  (E) 12, last sentence: a packet 4 sites wide on the counter f_0, ah = 0.15, 24 ticks: spread along z, lattice against the lines
def spread_f0(sig=4.0,a=0.15,N=24,L=64):
    x=np.arange(L)-L//2; X,Y,Zz=np.meshgrid(x,x,x,indexing='ij'); k1=2*np.pi*np.fft.fftfreq(L); KX,KY,KZ=np.meshgrid(k1,k1,k1,indexing='ij'); kk=[KX.ravel(),KY.ravel(),KZ.ravel()]
    y0=np.zeros((8,L,L,L)); y0[I('f0')]=np.exp(-(X**2+Y**2+Zz**2)/(4*sig**2)); y0/=np.sqrt((y0**2).sum())
    yk0=np.stack([np.fft.fftn(y0[i]).ravel() for i in range(8)],axis=1); yk=yk0.copy(); w=np.sqrt(a*a+kk[0]**2+kk[1]**2+kk[2]**2)
    for n in range(N):
        for j in range(3): yk=np.cos(kk[j])[:,None]*yk-1j*np.sin(kk[j])[:,None]*(yk@A[j].T)
        yk=np.cos(a)*yk+np.sin(a)*(yk@T.T)
    yc=np.cos(w*N)[:,None]*yk0+(np.sin(w*N)/w)[:,None]*(-1j*sum(kk[j][:,None]*(yk0@A[j].T) for j in range(3))+a*(yk0@T.T))
    rms=lambda q: np.sqrt(((np.abs(np.stack([np.fft.ifftn(q[:,i].reshape(L,L,L)) for i in range(8)]))**2).sum(0)*Zz**2).sum())
    return rms(yk),rms(yc)
rl,rc=spread_f0()
ok("11 packet 4 sites wide on f_0, ah = 0.15, 24 ticks: rms along z: lattice %.2f, the lines %.2f sites (the walkers' cloud: sqrt 24 = %.2f)"%(rl,rc,np.sqrt(24)),abs(rl-rc)<0.2 and rl>2*np.sqrt(24))
print("\nALL PASS" if not fails else "\nFAILED %d: %s"%(len(fails),[f[:50] for f in fails]))
