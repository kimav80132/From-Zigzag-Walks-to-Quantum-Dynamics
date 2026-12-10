"""inside_the_cone_seen_by_the_walk_in_x.py
Question (27 Nov 2026): how does the walk inside the light cone show up in MY view (a walker that always advances in x, every flip a gain)?
 A  One path that advances in t, cut into its straight pieces and each piece travelled the way our walker travels (x always increasing):
    at every left corner two walkers set off, at every right corner two arrive.
 B  The whole solution inside the cone (the reading in t, from one point) is our walk, every flip +, started from the WHOLE line x = 0:
    the worldline of the starting point feeds it. On the lattice this is exact.
Lattice: step h in x and in t (c = 1), p = a h; the loss is taken out.  --write draws inside_the_cone_in_your_view_1plus1.png"""
import numpy as np, sys
from math import factorial
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
a,h,N=1.3,0.005,700; p=a*h; W=N+2
# ---- the reading in t from one point: flip (+p into +, -p into -), then one step
Ap=np.zeros((N+1,2*W+1)); Am=np.zeros((N+1,2*W+1)); c0=W; Ap[0,c0]=1.0          # A[t, x]
for t in range(N):
    Ap[t+1,1:]=Ap[t,:-1]+p*Am[t,:-1]
    Am[t+1,:-1]=Am[t,1:]-p*Ap[t,1:]
# ---- our walk from the line x = 0: one step in x, every flip +p
X=120; T0,T1=0,N                                   # the data on x = 0 are known for t = 0..N (and are zero for t < 0)
colp=np.zeros(N+1+2*X+2); colm=np.zeros_like(colp); off=X+1                       # index = t + off
colp[off:off+N+1]=Ap[:,c0]; colm[off:off+N+1]=Am[:,c0]
valid_hi=N
for x in range(X):
    newp=np.zeros_like(colp); newm=np.zeros_like(colm)
    newp[1:]=colp[:-1]+p*colm[:-1]                 # forward counter: from (x, t-1) to (x+1, t), plus what flips into it
    newm[:-1]=colm[1:]+p*newp[:-1]                 # backward counter: from (x, t+1) to (x+1, t), plus what flips into it
    colp,colm=newp,newm; valid_hi-=1
ts=np.arange(0,valid_hi+1)
e=max(np.abs(colp[ts+off]-Ap[ts,c0+X]).max(),np.abs(colm[ts+off]-Am[ts,c0+X]).max())
check("B1 the solution inside the cone, taken on the line x = 0 for all t and then advanced in x by our walk's rule with EVERY flip a gain (+p), "
      "is the solution inside the cone at x = %d steps, at every time (largest difference %.1e): exact on the lattice"%(X,e), e<1e-10)
g0=lambda s: sum(s**k/factorial(k)**2 for k in range(60)); g1=lambda s: sum(s**k/(factorial(k)*factorial(k+1)) for k in range(60))
J0=lambda z: g0(-z*z/4); J1=lambda z: (z/2)*g1(-z*z/4)
tt=np.arange(40,N,40); eJ0=max(abs(Am[t,c0]/(2*h)+(a/2)*J0(a*t*h)) for t in tt); eJ1=max(abs(Ap[t,c0]/(2*h)+(a/2)*J1(a*t*h)) for t in tt)
check("B2 what the line x = 0 feeds in: after the first point, -(a/2) J1(a t) in the forward counter and -(a/2) J0(a t) in the backward counter "
      "(errors %.1e, %.1e): it changes sign as t goes on, at the frequency a"%(eJ1,eJ0), eJ1<1e-2 and eJ0<1e-2)
neg=(Am[:,c0][2::2]<0).sum(); pos=(Am[:,c0][2::2]>0).sum()
check("B3 so in our view no flip carries a minus; the signs are all in what the worldline feeds in (%d negative and %d positive entries on x = 0)"%(neg,pos), neg>0 and pos>0)
# ---- A: one path that advances in t
def corners(pieces):                                # pieces: (time length, direction +1 right / -1 left), listed upward
    pts=[(0.0,0.0)]
    for tau,s in pieces: pts.append((pts[-1][0]+s*tau,pts[-1][1]+tau))
    return np.array(pts)
PATH=[(0.9,+1),(0.7,-1),(1.1,+1),(0.6,-1),(0.8,+1)]; pts=corners(PATH)
def travel(k):                                      # piece k travelled with x increasing: (from, to, time sense)
    p0,p1=pts[k],pts[k+1]; return (p0,p1,+1) if p1[0]>p0[0] else (p1,p0,-1)
tr=[travel(k) for k in range(len(PATH))]
kinds=[]
for k in range(1,len(PATH)):
    c=pts[k]; arrive=sum(np.allclose(t[1],c) for t in (tr[k-1],tr[k])); leave=sum(np.allclose(t[0],c) for t in (tr[k-1],tr[k])); kinds.append((arrive,leave))
right_c=[k for k in range(1,len(PATH)) if PATH[k-1][1]==+1]; left_c=[k for k in range(1,len(PATH)) if PATH[k-1][1]==-1]
check("A1 a path that advances in t, its pieces travelled with x increasing: a piece going right is travelled upward in t (forward counter), a piece going "
      "left is travelled downward in t (backward counter); at each right corner two walkers arrive, at each left corner two set off",
      all(t[2]==s for t,(tau,s) in zip(tr,PATH)) and all(kinds[k-1]==(2,0) for k in right_c) and all(kinds[k-1]==(0,2) for k in left_c))
inside=abs(pts[-1,0])<pts[-1,1]
check("A2 the path ends inside the cone of its start (|x| < t), where no single walk of ours can go; each of its pieces alone is light-like",inside)
# ---- the two colourings of one path
sign=[1]
for k in range(1,len(PATH)): sign.append(sign[-1]*(-1 if PATH[k-1][1]==+1 else +1))      # the reading in t: -a at a turn from right to left, +a from left to right
counter=[s for tau,s in PATH]
check("A3 two colourings of one path. By COUNTER (going right Q+, going left Q-): changes at every corner. By SIGN (the product of the corner weights of "
      "the reading in t, Ord and Mann's blue and dashed): changes at every second corner, namely at each right corner (where two arrive) and at no left "
      "corner. Here: counters %s, signs %s"%(counter,sign),
      all(counter[k]!=counter[k+1] for k in range(len(PATH)-1)) and all((sign[k]!=sign[k-1])==(k in right_c) for k in range(1,len(PATH))))
cyc=[(counter[k],sign[k]) for k in range(len(PATH))]
check("A4 counter and sign together go round a cycle of four: (Q+,+) -> (Q-,-) -> (Q+,-) -> (Q-,+) -> (Q+,+): the cycle of Ord and Mann's regrouped path",
      cyc[:5]==[(1,1),(-1,-1),(1,-1),(-1,1),(1,1)])
print("ALL PASS" if ok else "SOME FAILED")
if "--write" in sys.argv:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    BL,OR,INK,MU,BG="#2a78d6","#eb6834","#1c1b19","#6b6862","#f1ede4"
    DOC="--doc" in sys.argv; L=lambda a,b: b if DOC else a
    fig,axs=plt.subplots(1,3,figsize=(15.6,6.6),dpi=200)
    def seg(ax,p,q,col,ls='-'):
        ax.plot([p[0],q[0]],[p[1],q[1]],color=col,lw=2.6,ls=ls,solid_capstyle='round',zorder=3)
        m=np.add(p,q)/2; dd=np.subtract(q,p); dd=dd/np.linalg.norm(dd)
        ax.add_patch(FancyArrowPatch(m-0.07*dd,m+0.07*dd,arrowstyle='-|>',mutation_scale=16,color=col,zorder=4,lw=0))
    top=pts[-1,1]
    for ax in axs:
        ax.fill([0,top+0.2,-(top+0.2)],[0,top+0.2,top+0.2],color=BG,zorder=0,lw=0)
        ax.plot([0,top+0.2],[0,top+0.2],color=MU,lw=0.8,ls=(0,(1,2)),zorder=1); ax.plot([0,-(top+0.2)],[0,top+0.2],color=MU,lw=0.8,ls=(0,(1,2)),zorder=1)
        ax.text(-1.9,top-0.1,"inside\nthe cone",fontsize=9.5,color=MU,ha='center',va='center')
    ax=axs[0]
    for k in range(len(PATH)): seg(ax,pts[k],pts[k+1],INK)
    ax.plot(*pts[0],'o',color=INK,ms=7,zorder=5); ax.plot(*pts[-1],'o',color=INK,ms=7,zorder=5)
    ax.text(0,-0.14,"start",ha='center',va='top',fontsize=11,color=INK); ax.text(pts[-1,0]+0.12,pts[-1,1]+0.02,"end",ha='left',va='center',fontsize=11,color=INK)
    ax.set_title("1  Read in t: one path, travelled upward",fontsize=11.5,color=INK,loc='left')
    ax=axs[1]
    for k,(p0,p1,s) in enumerate(tr):
        seg(ax,p0,p1,BL if s>0 else OR,'-' if s>0 else (0,(4,2.2))); m=(p0+p1)/2
        ax.text(m[0]+(0.2 if s>0 else -0.2)*(1 if True else 1),m[1]-0.16 if s>0 else m[1]-0.18,"$Q_+$" if s>0 else "$Q_-$",fontsize=13,color=INK,ha='center',va='center')
    for k in range(1,len(PATH)):
        c=pts[k]
        if k in right_c: ax.plot(*c,'o',color=INK,ms=7.5,zorder=6); ax.text(c[0]+0.12,c[1],"two arrive",fontsize=10,color=INK,ha='left',va='center')
        else: ax.plot(*c,'o',mfc='white',mec=INK,mew=1.6,ms=7.5,zorder=6); ax.text(c[0]-0.12,c[1],"two set off",fontsize=10,color=INK,ha='right',va='center')
    ax.plot(*pts[0],'o',mfc='white',mec=INK,mew=1.6,ms=7.5,zorder=6); ax.plot(*pts[-1],'o',color=INK,ms=7.5,zorder=6)
    ax.text(0,-0.14,"one sets off",ha='center',va='top',fontsize=10,color=INK); ax.text(pts[-1,0]+0.12,pts[-1,1]+0.02,"one arrives",ha='left',va='center',fontsize=10,color=INK)
    ax.set_title(L("2  The same lines in your view: each piece\n    travelled by a walker that only advances in x","2  The same lines in this walk's view: each piece\n    travelled by a walker that only advances in x"),fontsize=11.5,color=INK,loc='left')
    ax=axs[2]
    for k in range(len(PATH)):
        col=INK if sign[k]>0 else MU
        ax.plot([pts[k,0],pts[k+1,0]],[pts[k,1],pts[k+1,1]],color=col,lw=2.6 if sign[k]>0 else 2.2,ls='-' if sign[k]>0 else (0,(1.2,1.6)),solid_capstyle='round',zorder=3)
        m=(pts[k]+pts[k+1])/2; s_=PATH[k][1]
        ax.text(m[0]+(0.22 if s_>0 else -0.22),m[1]-0.16,"$+1$" if sign[k]>0 else "$-1$",fontsize=12.5,color=INK,ha='center',va='center')
    for k in range(1,len(PATH)):
        c=pts[k]
        if k in right_c: ax.plot(*c,'o',color=INK,ms=7.5,zorder=6); ax.text(c[0]+0.12,c[1],"sign changes",fontsize=10,color=INK,ha='left',va='center')
        else: ax.plot(*c,'o',mfc='white',mec=INK,mew=1.6,ms=7.5,zorder=6); ax.text(c[0]-0.12,c[1],"sign kept",fontsize=10,color=INK,ha='right',va='center')
    ax.plot(*pts[0],'o',mfc='white',mec=INK,mew=1.6,ms=7.5,zorder=6); ax.plot(*pts[-1],'o',color=INK,ms=7.5,zorder=6)
    ax.set_title(L("3  The same path coloured by its sign\n    (Ord and Mann's blue and dashed)","3  The same path with its sign\n    (Ord and Mann: way forward +1, way back -1)"),fontsize=11.5,color=INK,loc='left')
    for ax in axs:
        ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-2.6,2.9); ax.set_ylim(-1.0,top+0.45)
        x0,y0=-2.45,-0.85
        ax.annotate("",xy=(x0+0.5,y0),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color=MU,lw=1)); ax.text(x0+0.57,y0,"x",style='italic',color=MU,fontsize=11,va='center')
        ax.annotate("",xy=(x0,y0+0.5),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color=MU,lw=1)); ax.text(x0,y0+0.58,"t",style='italic',color=MU,fontsize=11,ha='center')
    fig.text(0.03,0.02,"solid blue: travelled with t going up ($Q_+$)        dashed orange: travelled with t going down ($Q_-$)        open dot: walkers set off        full dot: walkers arrive        in 3: solid $+1$, dotted $-1$",fontsize=9.5,color=MU)
    fig.subplots_adjust(wspace=0.03,left=0.02,right=0.98,top=0.9,bottom=0.08)
    fig.savefig("/mnt/user-data/outputs/"+L("inside_the_cone_in_your_view_1plus1.png","inside_the_cone_walk_view.png"),bbox_inches='tight',facecolor='white'); print("figure written")
