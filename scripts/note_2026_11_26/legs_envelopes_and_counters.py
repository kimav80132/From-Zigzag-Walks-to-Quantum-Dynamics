"""legs_envelopes_and_counters.py
Question (27 Nov 2026): two walkers between two measurement points, one from start to end, one from end to start, entwined. Are the
counters "parts of the first and parts of the second"?  Yes: that is Ord and Mann's construction (quant-ph/0208004, pp. 4-8, Fig. 2).
Three words kept apart here:
  LEG       who is travelling: the forward leg (start -> end) or the return leg (end -> start).
  ENVELOPE  the left side or the right side of the entwined pair at each time. Each envelope is an ordinary zigzag.
  ARM       the direction along x of a piece of an envelope: going right or going left.
The four counters of 1+1 are envelope x arm (u+, u-, v+, v-), and what a piece adds has the sign of its leg.
Draws legs_envelopes_counters_1plus1.png with --write."""
import numpy as np, sys
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
def pair(rng,n_areas=6,lens=None):
    x,t=0.0,0.0; d=1; fwd=[(x,t)]; ret=[(x,t)]; marks=[]
    for k in range(n_areas):
        t1,t2=(lens[k] if lens else rng.exponential(1.0,2)+0.2)
        Rc=(x+d*t1,t+t1); B=(x+d*t1-d*t2,t+t1+t2); Lc=(x-d*t2,t+t2)
        fwd+= [Rc,B]; ret+=[Lc,B]; marks+=[("corner",Rc[1]),("marker",B[1])]
        x,t=B; d=-d
    return np.array(fwd),np.array(ret)          # both listed with t going up; the return leg is travelled downward
def at(path,t):                                  # position and direction of a zigzag at time t
    i=min(np.searchsorted(path[:,1],t,side='right')-1,len(path)-2)
    (x0,t0),(x1,t1)=path[i],path[i+1]; return x0+(x1-x0)*(t-t0)/(t1-t0), np.sign(x1-x0)
rng=np.random.default_rng(0); c1=c2=c3=c4=True
for _ in range(40):
    f,r=pair(rng); tt=np.linspace(1e-3,f[-1,1]-1e-3,6000)
    xf=np.array([at(f,t) for t in tt]); xr=np.array([at(r,t) for t in tt])
    # 1: the forward leg turns at every other mark and goes straight through the others; the return leg does the opposite
    turn=lambda p,i: np.sign(p[i,0]-p[i-1,0])!=np.sign(p[i+1,0]-p[i,0])
    c1&=all(turn(f,i)==(i%2==1) for i in range(1,len(f)-1)) and all(turn(r,i)==(i%2==1) for i in range(1,len(r)-1))
    c1&=all(np.allclose(f[i],r[i]) for i in range(0,len(f),2))                 # they meet at the markers and nowhere else are equal
    right_is_f=xf[:,0]>=xr[:,0]                                                  # which leg is on the right at each time
    xR=np.where(right_is_f,xf[:,0],xr[:,0]); dR=np.where(right_is_f,xf[:,1],xr[:,1])
    xL=np.where(right_is_f,xr[:,0],xf[:,0]); dL=np.where(right_is_f,xr[:,1],xf[:,1])
    cornersR=np.sum(dR[1:]!=dR[:-1]); cornersL=np.sum(dL[1:]!=dL[:-1]); n_marks=len(f)-2      # marks strictly inside
    c2&=(cornersR==n_marks) and (cornersL==n_marks)
    colR=right_is_f; changes=np.where(colR[1:]!=colR[:-1])[0]
    # 3: opposite colours always (by construction of left/right); colour changes exactly at the markers, i.e. at every second corner
    c3&=len(changes)==len(f[2:-1:2]) and np.allclose(tt[changes],f[2:-1:2,1],atol=2*(tt[1]-tt[0]))
    # 4: on the right envelope the colour changes where it turns from going left to going right; on the left envelope the other way
    c4&=all(dR[i]==-1 and dR[i+1]==1 for i in changes) and all(dL[i]==1 and dL[i+1]==-1 for i in changes)
check("1 the forward leg turns at every other mark and goes straight through the marks between (the markers); the return leg goes through the same "
      "markers and turns between them; the two legs meet at the markers",c1)
check("2 the left side and the right side of the pair (the two envelopes) are each an ordinary zigzag: a corner at EVERY mark",c2)
check("3 each envelope is made of pieces of the forward leg and pieces of the return leg in turn: it changes leg at every second corner, at the markers, "
      "and the two envelopes are always on opposite legs",c3)
check("4 on the right envelope the change of leg is at the corners that turn it from going left to going right; on the left envelope at the corners "
      "that turn it from going right to going left (Ord and Mann's corner rule, p. 8)",c4)
print("ALL PASS" if ok else "SOME FAILED")
if "--write" in sys.argv:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    BL,OR,INK,MU,BG="#2a78d6","#eb6834","#1c1b19","#6b6862","#f1ede4"
    DOC="--doc" in sys.argv; LBL=lambda a,b: b if DOC else a
    lens=[(1.0,0.55),(0.8,0.75),(0.7,0.5)]; f,r=pair(None,3,lens); T_=f[-1,1]
    fig,axs=plt.subplots(1,3,figsize=(12.5,5.75),dpi=200)
    def seg(ax,p,q,col,ls='-',arrow=0,lw=2.6):
        ax.plot([p[0],q[0]],[p[1],q[1]],color=col,lw=lw,ls=ls,solid_capstyle='round',zorder=3)
        if arrow:
            m=np.add(p,q)/2; dd=np.subtract(q,p)*arrow; dd=dd/np.linalg.norm(dd)
            ax.add_patch(FancyArrowPatch(m-0.07*dd,m+0.07*dd,arrowstyle='-|>',mutation_scale=16,color=col,zorder=4,lw=0))
    DASH=(0,(4,2.2))
    # panel 1: the two legs
    ax=axs[0]
    for k in range(3): ax.fill([f[2*k,0],f[2*k+1,0],f[2*k+2,0],r[2*k+1,0]],[f[2*k,1],f[2*k+1,1],f[2*k+2,1],r[2*k+1,1]],color=BG,zorder=1)
    for i in range(len(f)-1): seg(ax,f[i],f[i+1],BL,arrow=+1); seg(ax,r[i],r[i+1],OR,DASH,arrow=-1)
    for i in range(0,len(f),2): ax.plot(*f[i],'o',color=INK,ms=6.5,zorder=5)
    ax.text(f[0,0],f[0,1]-0.13,"start",ha='center',va='top',fontsize=11,color=INK); ax.text(f[-1,0],f[-1,1]+0.1,"end",ha='center',va='bottom',fontsize=11,color=INK)
    ax.text(1.12,0.95,LBL("forward leg\n(start to end)","way forward\n(start to end)"),fontsize=10,color=INK,ha='left',va='center')
    ax.text(-0.68,0.55,LBL("return leg\n(end to start)","way back\n(end to start)"),fontsize=10,color=INK,ha='right',va='center')
    ax.set_title(LBL("1  Two legs: who is travelling","1  The way forward and the way back"),fontsize=11.5,color=INK,loc='left')
    # panels 2 and 3: the two envelopes, pulled apart a little
    g=0.07
    def envelopes():
        L,R=[],[]                                  # lists of (p,q,leg) ; leg = 'f' or 'r'
        for k in range(3):
            A_,C_,B_,D_=f[2*k],f[2*k+1],f[2*k+2],r[2*k+1]
            (R if C_[0]>D_[0] else L).extend([(A_,C_,'f'),(C_,B_,'f')]); (L if C_[0]>D_[0] else R).extend([(A_,D_,'r'),(D_,B_,'r')])
        return L,R
    L,R=envelopes()
    for ax,lab in ((axs[1],False),(axs[2],True)):
        for env,sh,name in ((L,-g,"u"),(R,+g,"v")):
            for p,q,leg in env:
                p2,q2=(p[0]+sh,p[1]),(q[0]+sh,q[1]); seg(ax,p2,q2,BL if leg=='f' else OR,'-' if leg=='f' else DASH)
                if lab:
                    m=np.add(p2,q2)/2; right=q[0]>p[0]; out=-1 if sh<0 else 1
                    inside=(right and out==-1 and False)
                    ax.text(m[0]+out*0.13,m[1]+(0.0),"$%s_{%s}$"%(name,"+" if right else "-"),fontsize=12.5,color=INK,ha='right' if out<0 else 'left',va='center')
    ax=axs[1]
    ax.text(-1.05,2.05,"left\nenvelope",fontsize=10.5,color=INK,ha='center',va='center'); ax.text(1.72,2.05,"right\nenvelope",fontsize=10.5,color=INK,ha='center',va='center')
    ax.set_title("2  Two envelopes: left and right",fontsize=11.5,color=INK,loc='left')
    ax=axs[2]; tc=2.5
    ax.plot([-1.25,1.75],[tc,tc],color=MU,lw=1,ls=(0,(1,2)),zorder=2); ax.text(1.78,tc,"one time",fontsize=9.5,color=MU,va='center',ha='left')
    for path,sh in ((f,0),(r,0)):
        xx,_=at(path,tc); s=-g if xx<max(at(f,tc)[0],at(r,tc)[0])-1e-9 else g; ax.plot(xx+s,tc,'o',color=INK,ms=5.5,zorder=6)
    ax.set_title("3  Four counters",fontsize=11.5,color=INK,loc='left')
    for ax in axs:
        ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.75,2.45); ax.set_ylim(-0.75,T_+0.45)
        x0,y0=-1.6,-0.6
        ax.annotate("",xy=(x0+0.6,y0),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color=MU,lw=1)); ax.text(x0+0.67,y0,"x",style='italic',color=MU,fontsize=11,va='center')
        ax.annotate("",xy=(x0,y0+0.6),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color=MU,lw=1)); ax.text(x0,y0+0.68,"t",style='italic',color=MU,fontsize=11,ha='center')
    fig.text(0.5,0.035,LBL("solid blue: a piece of the forward leg        dashed orange: a piece of the return leg        dots in 1: where the two legs meet","solid blue: a piece of the way forward        dashed orange: a piece of the way back        dots in 1: where the two cross"),fontsize=10,color=MU,ha="center")
    fig.subplots_adjust(wspace=0.06,bottom=0.09,top=0.93)
    fig.savefig("/mnt/user-data/outputs/"+LBL("legs_envelopes_counters_1plus1.png","entwined_pair_envelopes_counters.png"),bbox_inches='tight',facecolor='white'); print("figure written")
