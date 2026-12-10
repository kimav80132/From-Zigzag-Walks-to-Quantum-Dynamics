"""Does the cloud of walkers (where the walkers are, P+ + P-) behave like Dirac? (18 Nov 2026)
 1. 3+1: the cloud after N ticks is exactly three independent simple random walks (+-1 per tick on each axis, 1/2 each), for any a:
    the x- and y-coins always hop, and the sideways swaps make the time sense, hence the z-step, a fair coin every tick
 2. 1+1 (III.15a's tick): the cloud is a persistent walk (telegraph): the sense is kept with probability cos/(cos+sin), so it moves
    near the light cone for t < 1/a and only later diffuses; it depends on a
"""
import numpy as np, sys
from math import comb
sys.argv=[sys.argv[0]]
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Gx=np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]],float); Gy=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,-1],[0,0,1,0]],float)
K=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0]],float); Z=np.zeros((4,4)); I8=np.eye(8)
off=lambda G: np.block([[Z,G],[G.T,Z]])
Ax,Ay,T=off(Gx),off(Gy),np.block([[Z,K],[K,Z]]); Az=np.diag([1.,1,1,1,-1,-1,-1,-1])
def cloud(theta,N):
    L=2*N+3; o=L//2
    coins=[[(0.5*(I8+Ax),(1,0,0)),(0.5*(I8-Ax),(-1,0,0))],[(0.5*(I8+Ay),(0,1,0)),(0.5*(I8-Ay),(0,-1,0))],
           [(0.5*(I8+Az),(0,0,1)),(0.5*(I8-Az),(0,0,-1))],[(np.cos(theta)*I8+np.sin(theta)*T,(0,0,0))]]
    P=np.zeros((8,L,L,L)); P[0,o,o,o]=1      # cloud only: |W| weights, signs dropped (the sum over sign labels)
    for n in range(N):
        for coin in coins:
            g=sum(np.abs(M).sum(0) for M,_ in coin)[0]
            P=sum(np.roll(np.einsum('ij,jxyz->ixyz',np.abs(M),P),s,axis=(1,2,3)) for M,s in coin)/g
    return P.sum(0),o
N=12
b=np.zeros(2*N+3); o=N+1
for k in range(N+1): b[o+2*k-N]=comb(N,k)/2**N
prod=np.einsum('i,j,k->ijk',b,b,b)
errs=[np.abs(cloud(th,N)[0]-prod).max() for th in (0.05,0.15,0.6)]
ok("1. 3+1 cloud after %d ticks = product of three binomial walks, for a tau = 0.05, 0.15, 0.6: max differences %.0e %.0e %.0e (it does not depend on a)"
   %(N,*errs), max(errs)<1e-14)
# 2. 1+1: two senses, keep cos/(cos+sin), swap sin/(cos+sin)
def cloud11(theta,N):
    L=2*N+3; o=L//2; P=np.zeros((2,L)); P[0,o]=1; q=np.sin(theta)/(np.cos(theta)+np.sin(theta))
    for n in range(N):
        P=np.array([np.roll((1-q)*P[0]+q*P[1],1),np.roll(q*P[0]+(1-q)*P[1],-1)])
    x=np.arange(L)-o; d=P.sum(0); return np.sqrt((d*x*x).sum()), d
for th in (0.05,0.15):
    r=[cloud11(th,n)[0] for n in (6,12,24,96)]
    print("   1+1, a tau = %.2f: rms distance at ticks 6, 12, 24, 96: %s  (light cone: 6, 12, 24, 96; diffusion would be 2.4, 3.5, 4.9, 9.8)"%(th,np.round(r,2)))
r=cloud11(0.05,24)[0]
ok("2. 1+1 cloud: at a tau = 0.05 the rms distance after 24 ticks is %.2f, close to the light cone 24 (3+1 cloud: %.2f); it depends on a"%(r,np.sqrt(24)),
   r>15 and abs(cloud11(0.15,24)[0]-r)>1)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
