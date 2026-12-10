"""event_weight_in_chances_rest_and_motion.py
Question (28 Nov 2026): is the probability of "walk out, then walk back" = (all outward) x (all return), at rest AND in motion?
1+1, the walk read in t (III.15a): tick = shift H then coin R = cos(th) 1 + sin(th) T, on a ring. Start at one site A, column f:
Both sets of counters are carried (r = (u, v), III.15e); without a field they do not mix, so events close within each set (III.15a (F)).
  rest:   u0 = (1, 0), v0 = T u0 = (0, -1)   (III.8c: one set alone is not at rest, its count sloshes)
  motion: u = S u0, v = S v0, S = diag(e^(eta/2), e^(-eta/2))   (III.15c's boost), normalised
Each signed sum is written with CHANCES: an ordinary random walk whose walkers carry a +/- label (draft IV.5d (A), here in 1+1):
  Q = G [(share +) - (share -)],  G = g^n sum|f|,  g = cos th + sin th."""
import numpy as np
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
L,n,th=24,9,0.37; c_,s_=np.cos(th),np.sin(th); g=c_+s_
idx=lambda x,e:2*(x%L)+e                       # e=0 forward (moves right), e=1 backward (moves left)
H=np.zeros((2*L,2*L)); 
for x in range(L): H[idx(x+1,0),idx(x,0)]=1; H[idx(x-1,1),idx(x,1)]=1
R=np.kron(np.eye(L),np.array([[c_,s_],[-s_,c_]])); Tk1=R@H; Tk=np.kron(np.eye(2),Tk1); U=np.linalg.matrix_power(Tk,n); D=4*L   # two sets
def labelled(M):                                # the ordinary walk with a label: non-negative matrix on (label +, label -)
    P,N=np.maximum(M,0),np.maximum(-M,0); return np.block([[P,N],[N,P]])
Bout=np.linalg.matrix_power(labelled(Tk),n); Bback=np.linalg.matrix_power(labelled(Tk.T),n)
A=L//2; res={}
for name,eta in (("rest",0.0),("motion",1.1)):
    f=np.zeros(D); f[idx(A,0)]=np.exp(eta/2); f[2*L+idx(A,1)]=-np.exp(-eta/2); f/=np.linalg.norm(f); S1=np.abs(f).sum(); G=g**n*S1
    Q=U@f
    # walk out: a walker starts in a counter with chance |f|/sum|f|, label = sign of f; n ordinary random ticks (each choice has chance size/g)
    start=np.concatenate([np.maximum(f,0),np.maximum(-f,0)])/S1; out=Bout@start/g**n; po_p,po_m=out[:D],out[D:]
    a1=np.allclose(Q,G*(po_p-po_m)) and out.min()>=0 and np.isclose(out.sum(),1)
    # walk back from each X: n ordinary ticks of the reversed walk, then accepted at the start with chance |f|/sum|f| and the label times sign f
    pb_p=np.zeros(D); pb_m=np.zeros(D)
    for X in range(D):
        e=np.zeros(2*D); e[X]=1; b=Bback@e/g**n; bp,bm=b[:D],b[D:]
        w=np.abs(f)/S1; sg=np.sign(f)
        pb_p[X]=(w*(bp*(sg>0)+bm*(sg<0))).sum(); pb_m[X]=(w*(bm*(sg>0)+bp*(sg<0))).sum()
    a2=np.allclose(Q,G*(pb_p-pb_m)) and pb_p.min()>=0 and pb_m.min()>=0
    agree=po_p*pb_p+po_m*pb_m; dis=po_p*pb_m+po_m*pb_p; W=G*G*(agree-dis)
    a3=np.allclose(W,Q*Q) and W.min()>-1e-15 and np.isclose(W.sum(),1)
    rho=(Q*Q).reshape(2,L,2).sum((0,2)); xs=np.arange(L)-A; centre=(xs*rho).sum()
    q1=Tk@f; c1=(xs*(q1*q1).reshape(2,L,2).sum((0,2))).sum()          # centre after the first tick
    res[name]=(a1,a2,a3,centre,agree.sum(),dis.sum(),G,c1)
check("1 walk out, rest and motion: the signed sum is G x (share of walkers with label +  minus  share with label -), G = g^n sum|f|; the shares are "
      "chances of an ordinary random walk (non-negative, total 1)",res["rest"][0] and res["motion"][0])
check("2 walk back, rest and motion: the same number, from the same kind of walk run from the point back to the start",res["rest"][1] and res["motion"][1])
check("3 the event, rest and motion: weight at X = G^2 x [chance the two labels agree - chance they differ] = Q^2 >= 0 at every point and counter, "
      "total 1. Same rule in both cases",res["rest"][2] and res["motion"][2])
check("4 what motion changes is where the weight is: centre of the count after %d ticks: rest %.3f sites, motion %.3f sites; after the first tick "
      "the centre is at tanh(eta) = %.3f site exactly (a point start holds every speed, so later it is slower than tanh(eta) per tick: "
      "my first guess, tanh(eta) x ticks, was wrong)"%(n,res["rest"][3],res["motion"][3],np.tanh(1.1)),
      abs(res["rest"][3])<1e-12 and res["motion"][3]>1 and np.isclose(res["motion"][7],np.tanh(1.1)) and abs(res["rest"][7])<1e-12)
print("   sizes (motion): chance labels agree, summed over X = %.3e, differ = %.3e, difference = %.3e = 1/G^2 = %.3e (G = %.1f)"%(
      res["motion"][4],res["motion"][5],res["motion"][4]-res["motion"][5],1/res["motion"][6]**2,res["motion"][6]))
# pairs of single routes carry signs: count them by the same split (positive pairs / negative pairs), rest start
print("   sizes (rest): agree %.4e, differ %.4e, difference %.4e, G = %.3f; one set alone, start (1,1)/sqrt2: see the docstring"%(res["rest"][4],res["rest"][5],res["rest"][4]-res["rest"][5],res["rest"][6]))
print("   pairs of routes (motion): positive pairs %+.3f, negative pairs %+.3f"%(res["motion"][6]**2*res["motion"][4],-res["motion"][6]**2*res["motion"][5]))
print("   pairs of routes (rest): positive pairs %+.3f, negative pairs %+.3f, total %.3f"%(res["rest"][6]**2*res["rest"][4],-res["rest"][6]**2*res["rest"][5],
      res["rest"][6]**2*(res["rest"][4]-res["rest"][5])))
print("ALL PASS" if ok else "SOME FAILED")
