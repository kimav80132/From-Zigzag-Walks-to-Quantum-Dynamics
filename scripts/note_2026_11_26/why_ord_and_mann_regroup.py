"""why_ord_and_mann_regroup.py
Question (27 Nov 2026): why do Ord and Mann cut the entwined pair and regroup it into a left and a right path, when they could just take
the blue line (the path out) and the dashed line (the path back)?
Checked here on the lattice, every pair of n steps weighed exactly (step 1 in t, 1 in x, mark with probability p at each step):
 the blue line alone, the dashed line alone, and the left and right regrouped paths, each as a count and with the sign blue +1, dashed -1."""
import numpy as np
from collections import defaultdict
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
n,p=7,0.23; q=1-p
blue=defaultdict(float); red=defaultdict(float); env=defaultdict(float)      # blue[(x,heading,after)], env[(side,x,heading,colour)]
def record(w,xb,hb,ab,xr,hr,ar):
    blue[(xb,hb,ab)]+=w; red[(xr,hr,ar)]+=w
    b_left=(xb<xr) or (xb==xr and hb==-1)
    env[('L' if b_left else 'R',xb,hb,'b')]+=w; env[('R' if b_left else 'L',xr,hr,'r')]+=w
def rec(s,x0,d,w):                       # an area starts at time s at x0; the blue line heads d first, the dashed line -d
    m=n-s
    if m==0: record(w,x0,d,0,x0,-d,0); return
    for n1 in list(range(1,m+1))+[None]:                 # None: longer than m
        w1=q**m if n1 is None else p*q**(n1-1)
        for n2 in list(range(1,m+1))+[None]:
            w2=q**m if n2 is None else p*q**(n2-1)
            if n1 is not None and n2 is not None and n1+n2<=m:
                rec(s+n1+n2,x0+d*(n1-n2),-d,w*w1*w2); continue
            if n1 is None: xb,hb,ab=x0+d*m,d,0
            else: xb,hb,ab=x0+d*n1-d*(m-n1),-d,1
            if n2 is None: xr,hr,ar=x0-d*m,-d,0
            else: xr,hr,ar=x0-d*n2+d*(m-n2),d,1
            record(w*w1*w2,xb,hb,ab,xr,hr,ar)
rec(0,0,+1,1.0)
size=2*n+1; ix=lambda x: x+n
def evolve(start,mark):                  # states listed in `order`; one tick = one step in the heading, then with probability p the mark matrix
    k=len(start); dens=np.zeros((k,size)); 
    for i,v in enumerate(start): dens[i,n]=v
    for _ in range(n):
        dens=np.array([np.roll(dens[i],heads[i]) for i in range(k)]); dens=q*dens+p*(mark@dens)
    return dens
# --- the blue line alone: states (heading, before or after its corner)
order=[(+1,0),(-1,1),(-1,0),(+1,1)]; heads=[h for h,a in order]
Cb=np.zeros((4,4)); 
for i in range(4): Cb[(i+1)%4,i]=1       # R-before -> L-after -> L-before -> R-after -> R-before
B=np.array([[blue.get((x-n,h,a),0.0) for x in range(size)] for h,a in order])
check("1 the blue line alone obeys an equation of its own: four states (going right or left, before or after its corner), and a mark moves it one place "
      "round a cycle of four. Every entry is 0 or +1 and the total stays 1: a count, like the telegraph process",
      np.allclose(B,evolve([1,0,0,0],Cb)) and np.isclose(B.sum(),1))
Rd=np.array([[red.get((-(x-n),-h,a),0.0) for x in range(size)] for h,a in order])
check("2 the dashed line alone is the mirror image of the blue line: the same count, the same equation",np.allclose(Rd,B) and np.isclose(Rd.sum(),1))
# --- the left and the right regrouped paths: states (heading, colour)
order=[(-1,'r'),(+1,'r'),(-1,'b'),(+1,'b')]; heads=[h for h,c in order]
CL=np.zeros((4,4)); CL[1,0]=1; CL[2,1]=1; CL[3,2]=1; CL[0,3]=1      # L,dashed -> R,dashed -> L,blue -> R,blue -> L,dashed : colour changes when it turns from right to left
L=np.array([[env.get(('L',x-n,h,c),0.0) for x in range(size)] for h,c in order])
check("3 the left path as a count: also a cycle of four (going left or right, blue or dashed), entries 0 or +1, total 1",
      np.allclose(L,evolve([1,0,0,0],CL)) and np.isclose(L.sum(),1))
order2=[(+1,),(-1,)]; heads=[+1,-1]; T=np.array([[0,1],[-1,0]],float); S=np.array([[0,1],[1,0]],float)
sL=np.array([L[3]-L[1],L[2]-L[0]]); cL=np.array([L[3]+L[1],L[2]+L[0]])     # (going right, going left): blue minus dashed, blue plus dashed
check("4 on the left path, blue MINUS dashed obeys the tick (1-p) + p [[0,1],[-1,0]] (the flip, square -1), and blue PLUS dashed obeys "
      "(1-p) + p [[0,1],[1,0]] (the telegraph process)",np.allclose(sL,evolve([0,-1],T)) and np.allclose(cL,evolve([0,1],S)))
order=[(+1,'b'),(-1,'b'),(+1,'r'),(-1,'r')]; heads=[h for h,c in order]
Rr=np.array([[env.get(('R',x-n,h,c),0.0) for x in range(size)] for h,c in order]); heads=[+1,-1]
sR=np.array([Rr[0]-Rr[2],Rr[1]-Rr[3]])
check("5 the same on the right path, with the flip the other way round: (1-p) + p [[0,-1],[1,0]]",np.allclose(sR,evolve([1,0],-T)))
# --- the reason, on the two cycles of four
head_b=np.diag([+1,-1,-1,+1.]); col_b=None
C2b=Cb@Cb; C2L=CL@CL
headsL=np.diag([-1,+1,-1,+1.]); colourL=np.diag([-1,-1,+1,+1.])
check("6 THE REASON. Two marks later a piece of the left path has the SAME direction and the OTHER colour: the two travel together, so blue minus "
      "dashed is a difference of things at the same place going the same way, and two marks give it -1. Two marks later the blue line is still blue "
      "and has the OTHER direction: nothing travelling with it to subtract",
      np.allclose(C2L@headsL,headsL@C2L) and np.allclose(C2L@colourL,-colourL@C2L) and np.allclose(C2b@head_b,-head_b@C2b))
tot=sL.sum(axis=1)+0; 
check("7 totals after %d steps: blue line 1, dashed line 1; blue minus dashed on the left path has turned and shrunk: (%.4f, %.4f)"%(n,sL[0].sum(),sL[1].sum()),
      abs(np.hypot(sL[0].sum(),sL[1].sum())-np.hypot(q,p)**n)<1e-12)
print("ALL PASS" if ok else "SOME FAILED")
