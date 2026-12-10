"""IV.5d (E) in the names of the rows (f_0, f_x, f_y, f_xy | b_0, b_x, b_y, b_xy).  c = 1, one site = one tick, composed tick with the loss out.
Start: the walker at rest of IV.5a (C) 14 at t = 0, at one site: f_0 = 1/2, f_x = -1/2, b_y = 1/2, b_xy = -1/2 (length 1, sum of sizes 2).
 A. (E) 11, independent paths: W walkers, each takes one choice per piece with probability |weight| / (sum of sizes) and carries a sign label.
    Reading = 2 g^n (signed count) / W.  Predicted error (distance to the exact tick over all counters and sites): sqrt((4 g^{2n} - 1) / W).
 B. (E) 11, with cancelling: a walker leaves a child on each choice of a piece with probability |weight| (1/2 for a sideways choice, cos ah and
    sin ah for the coin), the child's label is the walker's times the sign of the weight; children of opposite label in the same counter at the
    same site cancel.  N0 starting walkers (N0/4 in each of the four counters).  Reading = 2 (signed count) / N0.
 C. (E) 12, third row (run with --row3; needs about 3 GB and 15 minutes): source 8 sites wide, ah = 0.05, 64 ticks, single precision.
"""
import numpy as np, sys
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); Z=np.zeros((4,4)); I8=np.eye(8)
A=[np.block([[Ax,Z],[Z,Ax]]),np.block([[Ay,Z],[Z,Ay]]),np.block([[Az,Z],[Z,-Az]])]; T=np.block([[Z,Az],[-Az,Z]])
REST=np.array([.5,-.5,0,0,0,0,.5,-.5]); ah=0.2
def coins(th): return [[(0.5*(I8+A[0]),(1,0,0)),(0.5*(I8-A[0]),(-1,0,0))],[(0.5*(I8+A[1]),(0,1,0)),(0.5*(I8-A[1]),(0,-1,0))],
                       [(0.5*(I8+A[2]),(0,0,1)),(0.5*(I8-A[2]),(0,0,-1))],[(np.cos(th)*I8+np.sin(th)*T,(0,0,0))]]
def apply(coin,f): return sum(np.roll(np.einsum('ij,jxyz->ixyz',M,f),s,axis=(1,2,3)) for M,s in coin)
if "--row3" not in sys.argv:
    NT=10; L=2*NT+3; o=L//2; cs=coins(ah); g=4*(np.cos(ah)+np.sin(ah)); show=(1,2,4,6,8,10)
    exact=[]; Q=np.zeros((8,L,L,L)); Q[:,o,o,o]=REST
    for n in range(NT):
        for coin in cs: Q=apply(coin,Q)
        exact.append(Q.copy())
    # A. independent paths
    def independent(W,seed):
        rng=np.random.default_rng(seed); cnt=rng.choice([0,1,6,7],size=W); sg=np.sign(REST)[cnt]; pos=np.zeros((W,3),int); res={}
        tabs=[]
        for coin in cs:
            outs=[(m,i) for m in range(len(coin)) for i in range(8)]
            pr=np.array([[abs(coin[m][0][i,j]) for (m,i) in outs] for j in range(8)]); pr/=pr.sum(1,keepdims=True)
            sn=np.array([[np.sign(coin[m][0][i,j]) for (m,i) in outs] for j in range(8)])
            tabs.append((np.cumsum(pr,axis=1),sn,np.array([i for m,i in outs]),np.array([coin[m][1] for m,i in outs])))
        for n in range(1,NT+1):
            for cum,sn,to,shf in tabs:
                k=(rng.random(W)[:,None]>cum[cnt]).sum(1); k=np.minimum(k,cum.shape[1]-1)
                sg=sg*sn[cnt,k]; pos=pos+shf[k]; cnt=to[k]
            if n in show:
                est=np.zeros((8,L,L,L)); np.add.at(est,(cnt,pos[:,0]+o,pos[:,1]+o,pos[:,2]+o),sg); est*=2*g**n/W
                res[n]=np.sqrt(((est-exact[n-1])**2).sum())
        return res
    # B. with cancelling
    def cancelling(N0,seed):
        rng=np.random.default_rng(seed); C=np.zeros((8,L,L,L),np.int64); C[:,o,o,o]=(np.sign(REST)*(N0//4)).astype(np.int64); res={}; alive={}
        for n in range(1,NT+1):
            for coin in cs:
                out=np.zeros_like(C)
                for M,s in coin:
                    for i,j in zip(*np.nonzero(M)):
                        kids=rng.binomial(np.abs(C[j]),min(abs(M[i,j]),1.0))*np.sign(C[j])*int(np.sign(M[i,j]))
                        out[i]+=np.roll(kids,s,axis=(0,1,2))
                C=out
            if n in show: res[n]=np.sqrt(((2*C/N0-exact[n-1])**2).sum()); alive[n]=np.abs(C).sum()/N0
        return res,alive
    ri=independent(10**6,1); rc6,al6=cancelling(10**6,2); rc7,al7=cancelling(10**7,3)
    print("tick | independent paths, 1e6 | predicted sqrt((4 g^2n - 1)/W) | with cancelling, 1e6 | with cancelling, 1e7 | walkers alive per starting walker (1e7) | sum of sizes of the exact reading / 2")
    for n in show:
        print("%4d | %10.4g | %10.4g | %.4f | %.4f | %.3f | %.3f"%(n,ri[n],np.sqrt((4*g**(2*n)-1)/1e6),rc6[n],rc7[n],al7[n],np.abs(exact[n-1]).sum()/2))
    r=np.array([rc6[n]/rc7[n] for n in show]); gr=(ri[10]/ri[6])**0.25
    okA=all(0.8<ri[n]/np.sqrt((4*g**(2*n)-1)/1e6)<1.25 for n in show); okB=all(2.9<x<3.4 for x in r[2:]) and rc7[10]<0.05      # measured from tick 4 on: 3.13, 3.12, 3.10, 3.15; at ticks 1 and 2 few sites are filled and the ratio scatters (2.48, 3.63)
    print("PASS" if okA else "FAIL","A independent paths follow the prediction (ratios %s); growth per tick between ticks 6 and 10: %.2f, g = %.2f"%(np.round([ri[n]/np.sqrt((4*g**(2*n)-1)/1e6) for n in show],2),gr,g))
    print("PASS" if okB else "FAIL","B with cancelling the error stays small; ten times more walkers: error smaller by %s (sqrt 10 = 3.16; checked from tick 4 on)"%np.round(r,2))
    print("ALL PASS" if okA and okB else "SOME FAIL")
else:
    f32=np.float32; wd,ahv,ticks,Lg=8,0.05,64,192
    x1=np.arange(Lg)-Lg//2; Xg,Yg,Zg=np.meshgrid(x1,x1,x1,indexing='ij'); rr=np.sqrt(Xg**2+Yg**2+Zg**2).astype(f32); env=np.exp(-(Xg**2+Yg**2+Zg**2)/(2*wd**2)); del Xg,Yg,Zg
    env/=np.sqrt((env**2).sum()); y0=(REST[:,None,None,None]*env[None]).astype(f32); s0=np.abs(y0).sum(dtype=np.float64)
    k1=2*np.pi*np.fft.fftfreq(Lg); KX,KY,KZ=np.meshgrid(k1,k1,k1,indexing='ij'); w=np.sqrt(ahv*ahv+KX**2+KY**2+KZ**2)
    envk=np.fft.fftn(env); cw=np.cos(w*ticks); sw=np.sin(w*ticks)/w
    # lines: y(t) = [cos(wt) + sin(wt)/w G] y0 with G = -i k.A + a T acting on the constant column REST
    yc=np.zeros((8,Lg,Lg,Lg),f32)
    for i in range(8):
        acc=cw*REST[i]*envk
        g_i=sum((-1j*[KX,KY,KZ][j])*(A[j][i]@REST) for j in range(3))+ahv*(T[i]@REST)
        acc=acc+sw*g_i*envk; yc[i]=np.fft.ifftn(acc).real.astype(f32)
    del KX,KY,KZ,w,cw,sw,envk
    Q=y0.copy(); mats=[[(M.astype(f32),s) for M,s in coin] for coin in coins(ahv)]
    for n in range(ticks):
        for coin in mats:
            new=np.zeros_like(Q)
            for M,s in coin:
                for i in range(8):
                    nz=np.nonzero(M[i])[0]
                    if len(nz): new[i]+=np.roll(sum(M[i,j]*Q[j] for j in nz),s,axis=(0,1,2))
            Q=new
    outs=lambda q: float((q*q).sum(0,dtype=np.float64)[rr>ticks+2*wd].sum()/(q*q).sum(dtype=np.float64))
    print("row 3: width 8, ah 0.05, 64 ticks, L = %d: distance %.3f, outside ct+2w: lattice %.2f %%, lines %.2f %%, sum of sizes over start: lattice %.2f, lines %.2f; count kept %.6f"
          %(Lg,np.sqrt(((Q-yc).astype(np.float64)**2).sum()),100*outs(Q),100*outs(yc),np.abs(Q).sum(dtype=np.float64)/s0,np.abs(yc).sum(dtype=np.float64)/s0,(Q.astype(np.float64)**2).sum()))
