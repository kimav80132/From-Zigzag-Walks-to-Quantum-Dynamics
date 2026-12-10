"""III.15a's event weight for the 3+1 walk on the forward/backward counters (18 Nov 2026: "all forward paths to a point times all backward paths").
Exact tick (loss out) = flip . z-coin . y-coin . x-coin, h = 1, a tau = theta. Every path is enumerated: N = 3 ticks.
 1. the tick is orthogonal, so the return walk is the transpose: coins in reverse order, each with its shift reversed and its matrix transposed
 2. outbound sum over all paths A -> X = Q_X (= U_XA); return sum over all paths X -> A = Q_X too
 3. event weight = sum over all (outbound, return) pairs = Q_X^2 at every point and counter; summed over X it is 1
 4. the pairs carry signs, the events do not: share of negative pairs and their total
"""
import numpy as np, itertools
from collections import defaultdict
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Gx=np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]],float); Gy=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,-1],[0,0,1,0]],float)
K=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0]],float); Z=np.zeros((4,4)); I8=np.eye(8)
off=lambda G: np.block([[Z,G],[G.T,Z]])
Ax,Ay,T=off(Gx),off(Gy),np.block([[Z,K],[K,Z]]); Az=np.diag([1.,1,1,1,-1,-1,-1,-1]); th=0.3; N=3
coins=[[(0.5*(I8+Ax),(1,0,0)),(0.5*(I8-Ax),(-1,0,0))],[(0.5*(I8+Ay),(0,1,0)),(0.5*(I8-Ay),(0,-1,0))],
       [(0.5*(I8+Az),(0,0,1)),(0.5*(I8-Az),(0,0,-1))],[(np.cos(th)*I8+np.sin(th)*T,(0,0,0))]]
back=[[(M.T,tuple(-s for s in sh)) for M,sh in coin] for coin in reversed(coins)]
# 1. orthogonality on a mode
k=np.array([0.4,-1.1,0.7]); U=I8.astype(complex)
for coin in coins: U=sum(M*np.exp(-1j*(k@np.array(s))) for M,s in coin)@U
Ub=I8.astype(complex)
for coin in back: Ub=sum(M*np.exp(-1j*(k@np.array(s))) for M,s in coin)@Ub
ok("1. tick orthogonal on a mode: |U^dagger U - 1| = %.0e; the reversed walk (transposed coins, shifts reversed, reverse order) is its inverse: %.0e"
   %(np.abs(U.conj().T@U-I8).max(),np.abs(Ub@U-I8).max()), np.abs(U.conj().T@U-I8).max()<1e-12 and np.abs(Ub@U-I8).max()<1e-12)
def paths(start,coinlist,ticks):
    cur=[(start,1.0)]                                # state = (counter, x, y, z); a path's weight is carried, paths kept separate
    for _ in range(ticks):
        for coin in coinlist:
            nxt=[]
            for (c,x,y,z),w in cur:
                for M,s in coin:
                    for i in np.nonzero(M[:,c])[0]:
                        nxt.append(((i,x+s[0],y+s[1],z+s[2]),w*M[i,c]))
            cur=nxt
    return cur
A=(0,0,0,0)
out=paths(A,coins,N)
byend=defaultdict(list)
for e,w in out: byend[e].append(w)
Qx={e:sum(ws) for e,ws in byend.items()}
# exact Q by matrix evolution on a lattice
L=2*N+3; o=L//2; q=np.zeros((8,L,L,L)); q[0,o,o,o]=1
for _ in range(N):
    for coin in coins: q=sum(np.roll(np.einsum('ij,jxyz->ixyz',M,q),s,axis=(1,2,3)) for M,s in coin)
e2=max(abs(Qx.get((c,x-o,y-o,z-o),0)-q[c,x,y,z]) for c in range(8) for x in range(L) for y in range(L) for z in range(L))
# return sums from every end point X
ret={}; maxe=0; npos=nneg=0; spos=sneg=0.0; total=0.0
for X,ws in byend.items():
    rp=[w for e,w in paths(X,back,N) if e==A]
    ret[X]=sum(rp)
    W=np.outer(ws,rp); total+=W.sum(); maxe=max(maxe,abs(W.sum()-Qx[X]**2))
    npos+=(W>1e-15).sum(); nneg+=(W<-1e-15).sum(); spos+=W[W>0].sum(); sneg+=W[W<0].sum()
e3=max(abs(ret[X]-Qx[X]) for X in byend)
ok("2. %d outbound paths over %d ticks; outbound sum = Q (matrix evolution) to %.0e at every point and counter; return sum = Q to %.0e"
   %(len(out),N,e2,e3), e2<1e-14 and e3<1e-14)
ok("3. event weight (all outbound x all return pairs) = Q_X^2 to %.0e at every X; summed over X: %.15f"%(maxe,total), maxe<1e-14 and abs(total-1)<1e-12)
ok("4. pairs: %d positive (total %+.3f), %d negative (total %+.3f); every event weight Q_X^2 >= 0"%(npos,spos,nneg,sneg), nneg>0 and abs(spos+sneg-1)<1e-12)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
