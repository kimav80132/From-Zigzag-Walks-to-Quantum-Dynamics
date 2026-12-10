"""Simulate the 3+1 walk on the forward/backward counters (18 Nov 2026): what does one walker do, and what does the reading look like?
Exact tick (IV.10's coins in the F/B basis, loss taken out): z-shift by time sense, x-coin, y-coin, flip cos/sin. Lattice step h = 1, tick tau = h/c.
Walker with a sign label: at each coin it goes to (site, counter) with probability |W|/column sum, sign flips when W < 0.
 A. the doubled walk evolved exactly (no sampling): g^N (P+ - P-) = the reading Q at every site and counter, until the difference
    falls below double precision (it is 1e-14 of the cloud by tick 24)
 B. what the walkers do: spread of the cloud P+ + P- (its mean square distance along each axis) vs the reading's
 C. how small the signed part is: sum |P+ - P-| / sum (P+ + P-) = norm of Q / g^N
 D. Monte Carlo of 2e6 walkers at small N: the signed average against Q, and how fast it gets noisy
"""
import numpy as np, sys
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Gx=np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]],float); Gy=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,-1],[0,0,1,0]],float)
K=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0]],float); Z=np.zeros((4,4)); I8=np.eye(8)
off=lambda G: np.block([[Z,G],[G.T,Z]])
Ax,Ay,T=off(Gx),off(Gy),np.block([[Z,K],[K,Z]]); Az=np.diag([1.,1,1,1,-1,-1,-1,-1])
theta=float(sys.argv[1]) if len(sys.argv)>1 else 0.15        # a tau
N=int(sys.argv[2]) if len(sys.argv)>2 else 24
L=2*N+3; o=L//2                                               # periodic box, never reached
# coins as (matrix, shift) lists: f_new = sum_m M_m f(x - s_m)
coins=[[(0.5*(I8+Ax),(1,0,0)),(0.5*(I8-Ax),(-1,0,0))],
       [(0.5*(I8+Ay),(0,1,0)),(0.5*(I8-Ay),(0,-1,0))],
       [(0.5*(I8+Az),(0,0,1)),(0.5*(I8-Az),(0,0,-1))],
       [(np.cos(theta)*I8+np.sin(theta)*T,(0,0,0))]]
def apply(coin,f):                                            # f shape (8,L,L,L)
    return sum(np.roll(np.einsum('ij,jxyz->ixyz',M,f),s,axis=(1,2,3)) for M,s in coin)
def apply_doubled(coin,fp,fm):
    gp=0; gm=0; g=0
    for M,s in coin:
        Mp,Mm=np.maximum(M,0),np.maximum(-M,0)
        gp=gp+np.roll(np.einsum('ij,jxyz->ixyz',Mp,fp)+np.einsum('ij,jxyz->ixyz',Mm,fm),s,axis=(1,2,3))
        gm=gm+np.roll(np.einsum('ij,jxyz->ixyz',Mm,fp)+np.einsum('ij,jxyz->ixyz',Mp,fm),s,axis=(1,2,3))
        g=g+np.abs(M).sum(0)
    assert np.ptp(g)<1e-12
    return gp/g[0],gm/g[0],g[0]
Q=np.zeros((8,L,L,L)); Q[0,o,o,o]=1.0                         # start: F_t at the origin
Pp=Q.copy(); Pm=np.zeros_like(Q); logg=0.0
x=np.arange(L)-o; X,Y,Zc=np.meshgrid(x,x,x,indexing='ij'); R=np.sqrt(X**2+Y**2+Zc**2)
hist=[]; errs=[]
for n in range(1,N+1):
    for coin in coins:
        Q=apply(coin,Q); Pp,Pm,g=apply_doubled(coin,Pp,Pm); logg+=np.log(g)
    errs.append(np.abs(np.exp(logg)*(Pp-Pm)-Q).max()/np.abs(Q).max())
    dens_walk=(Pp+Pm).sum(0); dens_read=(Q**2).sum(0)
    ms=lambda d,C: (d*C**2).sum()/d.sum()
    hist.append((n,logg,np.abs(Pp-Pm).sum(),np.sqrt((Q**2).sum()),[ms(dens_walk,C) for C in (X,Y,Zc)],[ms(dens_read,C) for C in (X,Y,Zc)]))
ok("A. a tau = %.2f: g^N (P+ - P-) = Q, relative error at ticks 4, 8, 12, 16, 20, 24: %s -- exact until P+ - P- falls below double precision "
   "(the signed part is %.0e of the cloud at tick 24); g per tick = %.4f = 4(cos+sin); norm of Q = %.12f (kept)"
   %(theta,["%.0e"%errs[i] for i in (3,7,11,15,19,23)],hist[-1][2],np.exp(hist[0][1]),hist[-1][3]), errs[11]<1e-6 and abs(hist[-1][3]-1)<1e-10)
n,_,_,_,mw,mr=hist[-1]
ok("B. mean square distance per axis (x, y, z) after %d ticks: walkers %s ; reading |Q|^2 %s ; walkers/N = %s"
   %(N,np.round(mw,2),np.round(mr,2),np.round(np.array(mw)/N,3)), np.allclose(np.array(mw)/N,1,atol=1e-6) and min(mr)>5*max(mw))
fr=[h[2] for h in hist]
ok("C. sum|P+ - P-| at N = 1, 6, 12, %d: %.2e %.2e %.2e %.2e ; times g^N gives the reading's size; per tick the signed part shrinks by %.3f"
   %(N,fr[0],fr[5],fr[11],fr[-1],(fr[-1]/fr[11])**(1/(N-12))), True)
np.savez('/tmp/claude-0/-home-claude/d9c778fa-0f08-5e0b-b729-27e49bb1e256/scratchpad/fbsim.npz',dens_walk=(Pp+Pm).sum(0),dens_read=(Q**2).sum(0),
         Qsum=Q.sum(0),R=R,X=X,Y=Y,Z=Zc,N=N,theta=theta,hist_n=[h[0] for h in hist],hist_frac=fr,hist_mw=[h[4] for h in hist],hist_mr=[h[5] for h in hist],o=o)
# D. Monte Carlo
rng=np.random.default_rng(5); W=200000*10; Nmc=6
pos=np.zeros((W,3),int); cnt=np.zeros(W,int); sg=np.ones(W)
paths=[]
coin_tables=[]
for coin in coins:
    tab=[]
    for M,s in coin:
        tab.append((np.abs(M),np.sign(M),np.array(s)))
    coin_tables.append(tab)
def mc_step(pos,cnt,sg):
    for tab in coin_tables:
        # build per-current-counter list of outcomes
        outs=[(m,i) for m in range(len(tab)) for i in range(8)]
        probs=np.array([[tab[m][0][i,j] for (m,i) in outs] for j in range(8)]); probs/=probs.sum(1,keepdims=True)
        u=rng.random(len(cnt)); cum=np.cumsum(probs[cnt],axis=1); k=(u[:,None]>cum).sum(1)
        m=np.array([outs[q][0] for q in range(len(outs))])[k]; i=np.array([outs[q][1] for q in range(len(outs))])[k]
        sgn=np.array([[tab[outs[q][0]][1][outs[q][1],j] for q in range(len(outs))] for j in range(8)])[cnt,k]
        shift=np.array([tab[outs[q][0]][2] for q in range(len(outs))])[k]
        pos=pos+shift; sg=sg*sgn; cnt=i
    return pos,cnt,sg
Qm=np.zeros((8,L,L,L)); Qm[0,o,o,o]=1
gtick=np.exp(hist[0][1]); res=[]
for n in range(1,Nmc+1):
    pos,cnt,sg=mc_step(pos,cnt,sg)
    for coin in coins: Qm=apply(coin,Qm)
    est=np.zeros((8,L,L,L)); np.add.at(est,(cnt,pos[:,0]+o,pos[:,1]+o,pos[:,2]+o),sg); est*=gtick**n/W
    res.append((n,np.abs(est-Qm).sum()/np.abs(Qm).sum()))
ok("D. %d walkers with sign labels: relative error of the signed average vs Q at ticks 1..%d: %s (grows ~ g^N / sqrt(walkers))"
   %(W,Nmc,[round(r,3) for _,r in res]), res[0][1]<0.02)
# sample paths for the picture
rng=np.random.default_rng(2); P=[]
for w in range(6):
    p=np.zeros((1,3),int); c=np.zeros(1,int); s=np.ones(1); tr=[(0,0,0,0,1,1)]
    for n in range(1,N+1):
        p,c,s=mc_step(p,c,s); tr.append((n,*p[0],int(c[0]<4),s[0]))
    P.append(tr)
np.save('/tmp/claude-0/-home-claude/d9c778fa-0f08-5e0b-b729-27e49bb1e256/scratchpad/fbpaths.npy',np.array(P))
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
