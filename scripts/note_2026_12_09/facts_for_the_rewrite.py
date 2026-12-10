"""facts_for_the_rewrite.py  (9 Dec 2026)  Facts needed to rewrite IV.5a in the rows f, b (new form: flip G between the rows).
Raw columns of the new form: f = (f_0, f_x, f_y, f_xy),  w = raw backward column = (b_y, -b_xy, b_0, -b_x).  Document's present sets: u, v with (6)."""
import sympy as sp, random
Ax=sp.Matrix([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]]); Ay=sp.Matrix([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]]); Az=sp.diag(1,-1,-1,1)
T=sp.Matrix([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]]); I4=sp.eye(4); Z4=sp.zeros(4,4); om=Ax*Ay*Az; A=[Ax,Ay,Az]
K=sp.Matrix([[0,0,1,0],[0,0,0,-1],[1,0,0,0],[0,-1,0,0]])          # b = K w
ok=[]
def P(flag,msg): ok.append(bool(flag)); print(("PASS " if flag else "FAIL ")+msg)
f=sp.Matrix(sp.symbols('f_0 f_x f_y f_xy',real=True))
# F1. rest in the rows.  Uniform new-form solution: d_t f = a T w, d_t w = a T f.  Total flow f.A f + w.A w and its rate.
W1=om*T                                                           # candidate: w = +- omega T f
for sg in (1,-1):
    w=sg*W1*f
    flow=[sp.expand((f.T*k*f)[0]+(w.T*k*w)[0]) for k in A]
    keeps=sp.simplify(T*f-sg*W1*(T*w))==sp.zeros(4,1)             # the relation w = sg omega T f is kept by the flip: d_t w = a T f must equal sg omega T d_t f = sg omega T a T w
    P(flow==[0,0,0] and keeps, "F1 (%+d) w = %s omega T f: total flow zero for every f, and the flip keeps the relation"%(sg,'+' if sg==1 else '-'))
    b=K*w; print("      in names (b_0, b_x, b_y, b_xy) =",list(b))
# nothing else: write w = omega T (f) + xi-type deviation; search numerically that zero flow at all times forces w = +- omega T f
random.seed(7); a=sp.Rational(1,1); good=True
import numpy as np
def flow_np(F,Wv): 
    return np.array([F@np.array(k.tolist(),dtype=float)@F+Wv@np.array(k.tolist(),dtype=float)@Wv for k in A])
Tn=np.array(T.tolist(),dtype=float); Wn=np.array(W1.tolist(),dtype=float)
# the flow and its first and second time derivatives vanish  <=>  rest;  least squares over w for random f, from random starts
from scipy.optimize import least_squares
def resid(wv,F):
    out=[]
    Fc,Wc=F.copy(),wv.copy()
    for step in range(6):
        out+=list(flow_np(Fc,Wc)); h=0.37
        # exact uniform evolution: (f, w) -> rotate by the flip generator G for time h
        G8=np.block([[np.zeros((4,4)),Tn],[Tn,np.zeros((4,4))]]); 
        from scipy.linalg import expm
        X=expm(h*G8)@np.concatenate([Fc,Wc]); Fc,Wc=X[:4],X[4:]
    return np.array(out)
hits=0; tot=0
for trial in range(40):
    F=np.random.RandomState(trial).randn(4); w0=np.random.RandomState(100+trial).randn(4)
    r=least_squares(resid,w0,args=(F,),xtol=1e-14,ftol=1e-14,gtol=1e-14)
    if r.cost<1e-20:
        tot+=1; wt=r.x
        if min(np.linalg.norm(wt-Wn@F),np.linalg.norm(wt+Wn@F))<1e-6: hits+=1
P(tot>=10 and hits==tot, "F1b %d searches reached zero flow at all times (of 40 random starts); every one ended on w = +omega T f or w = -omega T f"%tot)
# F2. one of the document's sets alone (v = 0) in the new names
u=sp.Matrix(sp.symbols('u1:5',real=True)); r2=1/sp.sqrt(2)
fn=r2*(u); wn=r2*(u)                                               # from u = (f + w)/r2... with v = 0:  f = (u - omega v)/r2 = u/r2, w = (u + omega v)/r2 = u/r2
bn=K*wn
P(sp.simplify(bn[0]-fn[2])==0 and sp.simplify(bn[1]+fn[3])==0 and sp.simplify(bn[2]-fn[0])==0 and sp.simplify(bn[3]+fn[1])==0,
  "F2 one present set alone (v = 0) is, in the new names, the eight with four ties: b_0 = f_y, b_x = -f_xy, b_y = f_0, b_xy = -f_x")
print("ALL PASS" if all(ok) else "SOME FAIL")
