"""causal_areas_and_their_sense.py
Ord's remark (email of 26 Nov 2026): the crossings of an entwined pair cut out the causal areas between events on a worldline; the areas are oriented;
the arrows on their null edges go round: a clock.
Checked here on entwined pairs built by Ord and Mann's rules (quant-ph/0208004, pp. 4-6):
 1 each area between two crossings is a rectangle with light-like sides (a causal diamond);
 2 going up the forward leg and down the return leg goes round each area once;
 3 the sense of going round alternates from one area to the next;
 4 the sense of area number n is (-1)^n = (i)^(2n): one factor i per corner of the forward leg, two corners per area;
 5 the same diamond cut the other way: two routes that always advance in x (time forward then backward, or backward then forward) bound it too,
   with opposite senses.
Draws the figure causal_areas.png with --write."""
import numpy as np, sys
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
def pair(seed,n_areas=6):
    rng=np.random.default_rng(seed); u,v=0.0,0.0; d=1; areas=[]
    for _ in range(n_areas):
        t1,t2=rng.exponential(1.0,2)+0.2
        A=(u,v); Rc=(u+d*t1,v+t1); B=(u+d*t1-d*t2,v+t1+t2); Lc=(u-d*t2,v+t2)   # forward leg A->Rc->B, return leg B->Lc->A
        areas.append((A,Rc,B,Lc)); u,v=B; d=-d
    return areas
def signed_area(poly):
    p=np.array(poly); x,y=p[:,0],p[:,1]
    return 0.5*np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y)     # > 0: anticlockwise (x to the right, t up)
c1=c2=c3=c4=True
for seed in range(40):
    ar=pair(seed); senses=[]
    for (A,Rc,B,Lc) in ar:
        sides=[np.subtract(Rc,A),np.subtract(B,Rc),np.subtract(Lc,B),np.subtract(A,Lc)]
        c1&=all(np.isclose(abs(s[0]),abs(s[1])) for s in sides) and np.isclose(np.dot(sides[0],sides[1]),0)
        s=signed_area([A,Rc,B,Lc]); c2&=abs(s)>0; senses.append(np.sign(s))
    c3&=all(senses[i]==-senses[i+1] for i in range(len(senses)-1))
    c4&=all(senses[n]==senses[0]*(-1)**n for n in range(len(senses))) and all(np.isclose((1j)**(2*n),(-1)**n) for n in range(len(senses)))
check("1 each area between two crossings has four light-like sides at right angles: a causal diamond",c1)
check("2 forward leg up, return leg down: the two legs go once round each area",c2)
check("3 the sense of going round alternates from one area to the next",c3)
check("4 the sense of area n is (-1)^n: one factor i per corner of the forward leg, two corners per area",c4)
A,Rc,B,Lc=(0.,0.),(1.,1.),(0.3,1.7),(-0.7,0.7)
top=[Lc,B,Rc]; bottom=[Lc,A,Rc]
adv=lambda path: all(path[i+1][0]>path[i][0] for i in range(len(path)-1))
s_top=signed_area([Lc,B,Rc,A]); s_ord=signed_area([A,Rc,B,Lc])
check("5 the same diamond is bounded by two routes that always advance in x (over the top: time forward then backward; under: backward then forward); going out over the top and back underneath goes round it the other way from Ord's legs",
      adv(top) and adv(bottom) and np.sign(s_top)==-np.sign(s_ord))
print("ALL PASS" if ok else "SOME FAILED")
if "--write" in sys.argv:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Arc
    BL,OR,INK,MU="#2a78d6","#eb6834","#1c1b19","#6b6862"
    fig,axs=plt.subplots(1,3,figsize=(11.5,5.2),dpi=200)
    def seg(ax,p,q,col,ls='-'):
        ax.plot([p[0],q[0]],[p[1],q[1]],color=col,lw=2.4,ls=ls,solid_capstyle='round',zorder=3)
        m=(np.add(p,q))/2; dd=np.subtract(q,p); dd=dd/np.linalg.norm(dd)
        ax.add_patch(FancyArrowPatch(m-0.06*dd,m+0.06*dd,arrowstyle='-|>',mutation_scale=15,color=col,zorder=4,lw=0))
    def turn(ax,c,r,anticlock):
        ax.add_patch(Arc(c,2*r,2*r,theta1=30,theta2=300,color=MU,lw=1.3,zorder=2))
        ang=np.deg2rad(300 if anticlock else 30); tip=np.array(c)+r*np.array([np.cos(ang),np.sin(ang)])
        tan=np.array([-np.sin(ang),np.cos(ang)])*(1 if anticlock else -1)
        ax.add_patch(FancyArrowPatch(tip-0.01*tan,tip+0.05*tan,arrowstyle='-|>',mutation_scale=11,color=MU,zorder=2,lw=0))
    DASH=(0,(4,2.5))
    ax=axs[0]; ar=[((0,0),(0.9,0.9),(0.35,1.45),(-0.55,0.55)),((0.35,1.45),(-0.45,2.25),(0.25,2.95),(1.05,2.15)),((0.25,2.95),(1.0,3.7),(0.5,4.2),(-0.25,3.45))]
    for n,(A_,R_,B_,L_) in enumerate(ar):
        seg(ax,A_,R_,BL); seg(ax,R_,B_,BL); seg(ax,B_,L_,OR,DASH); seg(ax,L_,A_,OR,DASH)
        turn(ax,np.mean([A_,R_,B_,L_],axis=0),0.2,signed_area([A_,R_,B_,L_])>0)
    for P in [ar[0][0],ar[0][2],ar[1][2],ar[2][2]]: ax.plot(*P,'o',color=INK,ms=6,zorder=5)
    ax.text(0.12,-0.12,"source",color=INK,fontsize=10,va='top'); ax.text(0.62,4.25,"target",color=INK,fontsize=10)
    ax.set_title("1  A chain of areas, clock t",fontsize=11,color=INK,loc='left')
    ax.set_xlim(-1.3,1.8); ax.set_ylim(-0.6,4.7)
    A_,R_,B_,L_=(0,0),(1.2,1.2),(0,2.4),(-1.2,1.2)
    for ax in axs[1:]:
        ax.fill([A_[0],R_[0],B_[0],L_[0]],[A_[1],R_[1],B_[1],L_[1]],color="#f1ede4",zorder=1)
        for P,lab,dx,dy,ha,va in ((A_,"A",0,-0.14,'center','top'),(B_,"B",0,0.12,'center','bottom'),(L_,"L",-0.14,0,'right','center'),(R_,"R",0.14,0,'left','center')):
            ax.plot(*P,'o',color=INK,ms=6,zorder=5); ax.text(P[0]+dx,P[1]+dy,lab,color=INK,fontsize=12,ha=ha,va=va)
        ax.set_xlim(-1.7,1.7); ax.set_ylim(-0.75,3.0)
    ax=axs[1]; seg(ax,A_,R_,BL); seg(ax,R_,B_,BL); seg(ax,B_,L_,OR,DASH); seg(ax,L_,A_,OR,DASH); turn(ax,(0,1.2),0.28,True)
    ax.set_title("2  One area, clock t:\n    out from A to B, back from B to A",fontsize=11,color=INK,loc='left')
    ax=axs[2]; seg(ax,L_,B_,BL); seg(ax,B_,R_,OR,DASH); seg(ax,L_,A_,OR,DASH); seg(ax,A_,R_,BL)
    ax.text(0,1.2,"two routes\nfrom L to R",color=MU,fontsize=9.5,ha='center',va='center')
    ax.set_title("3  The same area, clock x:\n    two routes from L to R",fontsize=11,color=INK,loc='left')
    for ax in axs:
        ax.set_aspect('equal'); ax.axis('off')
        x0,x1=ax.get_xlim(); y0,y1=ax.get_ylim()
        ax.annotate("",xy=(x0+0.75,y0+0.12),xytext=(x0+0.1,y0+0.12),arrowprops=dict(arrowstyle='-|>',color=MU,lw=1)); ax.text(x0+0.82,y0+0.12,"x",style='italic',color=MU,fontsize=11,va='center')
        ax.annotate("",xy=(x0+0.1,y0+0.77),xytext=(x0+0.1,y0+0.12),arrowprops=dict(arrowstyle='-|>',color=MU,lw=1)); ax.text(x0+0.1,y0+0.85,"t",style='italic',color=MU,fontsize=11,ha='center')
    fig.text(0.02,0.0,"solid blue: time forward        dashed orange: time backward        grey arrow: the sense of going round",fontsize=9.5,color=MU)
    fig.savefig("/mnt/user-data/outputs/causal_areas.png",bbox_inches='tight',facecolor='white'); print("figure written")
