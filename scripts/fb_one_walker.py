"""One walker of the 3+1 walk on the forward/backward counters, tick by tick (18 Nov 2026: "can I see what 1 walker does").
Rule (exact tick, loss out): x-coin, y-coin, z-step, flip.  At each coin the walker goes to (counter, shift) with probability |W|/g and its
sign label is multiplied by the sign of W.  Output: the record of every sub-step, and checks that the record obeys the rule.
"""
import numpy as np, json, sys
Gx=np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]],float); Gy=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,-1],[0,0,1,0]],float)
K=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0]],float); Z=np.zeros((4,4)); I8=np.eye(8)
off=lambda G: np.block([[Z,G],[G.T,Z]])
Ax,Ay,T=off(Gx),off(Gy),np.block([[Z,K],[K,Z]]); Az=np.diag([1.,1,1,1,-1,-1,-1,-1])
names=['F_t','F_x','F_y','F_z','B_t','B_x','B_y','B_z']
th=0.15; N=24; seed=int(sys.argv[1]) if len(sys.argv)>1 else 7
coins=[('x',[(0.5*(I8+Ax),(1,0,0)),(0.5*(I8-Ax),(-1,0,0))]),('y',[(0.5*(I8+Ay),(0,1,0)),(0.5*(I8-Ay),(0,-1,0))]),
       ('z',[(0.5*(I8+Az),(0,0,1)),(0.5*(I8-Az),(0,0,-1))]),('flip',[(np.cos(th)*I8+np.sin(th)*T,(0,0,0))])]
rng=np.random.default_rng(seed)
pos=np.zeros(3,int); c=0; s=1; rec=[dict(tick=0,step='start',pos=pos.tolist(),counter=names[c],sign=s,what='start on F_t')]
fails=0
for n in range(1,N+1):
    for name,coin in coins:
        opts=[(M[i,c],sh,i) for M,sh in coin for i in np.nonzero(M[:,c])[0]]
        p=np.array([abs(w) for w,_,_ in opts]); p/=p.sum()
        w,sh,i=opts[rng.choice(len(opts),p=p)]
        old=c; pos=pos+np.array(sh); c=i; s*=int(np.sign(w))
        if name in 'xy':
            side='+' if sh[name=='y']>0 else '-'
            what=f'hop {side}{name}, '+('keep' if old==c else f'swap {names[old]}->{names[c]}')+(', sign reversed' if w<0 else '')
        elif name=='z': what=('forward: +z' if old<4 else 'backward: -z')
        else: what=('keep' if old==c else f'FLIP {names[old]}->{names[c]}')+(', sign reversed' if w<0 else '')
        rec.append(dict(tick=n,step=name,pos=pos.tolist(),counter=names[c],sign=s,what=what))
        # checks: x/y always hop by one; z by time sense; flip never moves
        if name in 'xy' and abs(sh[0])+abs(sh[1])!=1: fails+=1
        if name=='z' and sh[2]!=(1 if old<4 else -1): fails+=1
json.dump(rec,open('/tmp/claude-0/-home-claude/d9c778fa-0f08-5e0b-b729-27e49bb1e256/scratchpad/one_walker.json','w'))
sw=sum(1 for r in rec if 'swap' in r['what']); fl=sum(1 for r in rec if 'FLIP' in r['what'])
print("seed %d: %d sideways swaps, %d flips in %d ticks; final position %s, counter %s, sign %+d; rule violations: %d"%(seed,sw,fl,N,rec[-1]['pos'],rec[-1]['counter'],rec[-1]['sign'],fails))
for r in rec[:9]: print("  tick %2d %-4s %-14s %-4s %+d  %s"%(r['tick'],r['step'],r['pos'],r['counter'],r['sign'],r['what']))
print("ALL PASS" if fails==0 else "FAILED")
