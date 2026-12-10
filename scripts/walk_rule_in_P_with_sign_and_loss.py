"""Can the detector lines, with a loss factor put back, be written as a walk rule in P (probabilities)?  (question of 18 Nov 2026)
Method: a step with signed entries W is the same as a step with probabilities on (state, sign label): the walker goes to i with weight |W_ij|
and its sign label flips when W_ij < 0.  The weights per column then add to g = sum_i |W_ij|, not 1; dividing by g each tick is the LOSS.
Readings: Q = g^N (P_+ - P_-), P_+ and P_- the probabilities of being at a state with sign label + and -.
 1. 1+1, read in t (III.15a's tick): g = cos(a dt) + sin(a dt) per tick, so the loss is e^{-a t}: finite rate a, as in III.1.
    The rule: move by the sense; keep (prob ~ 1 - a dt) or flip (prob ~ a dt); a flip from + to - reverses the sign label (III.15a's rule).
    Exact on a ring: g^N (P_+ - P_-) = the signed path sum, at every site and sense.
 2. 3+1, IV.10's tick on IV.4b's four real counters (x-coin, y-coin, z-coin, then the flip): g = 2 for the x-coin, 2 for the y-coin, 1 for the
    z-coin, cos + sin for the flip.  Loss per tick 1/(4(cos+sin)): a rate (ln 4)/dt + a, which grows without bound as the tick shrinks.
 3. the x-coin as probabilities: from a forward counter, four outcomes of 1/4 each: step +x keeping it, step +x to its partner,
    step -x keeping it, step -x to its partner with the sign label reversed (IV.4c (D)'s U-turn signs)
 4. exact on a small 3D lattice: (4(cos+sin))^N (P_+ - P_-) = the four counters of IV.10's tick; and how small P_+ - P_- is against P_+ + P_- = 1
 5. relabelling the counters by signs and order (all 384 signed permutations) cannot lower the factor 4
"""
import numpy as np, itertools
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
def doubled(W):                                  # probabilities on (state, sign): [[W+, W-],[W-, W+]] / column sum
    Wp, Wm = np.maximum(W,0), np.maximum(-W,0); D=np.block([[Wp,Wm],[Wm,Wp]]); g=D.sum(0)
    return D, g
# ---------- 1. 1+1 ----------
L, th, N = 11, 0.21, 17
U=np.zeros((2*L,2*L)); C,S=np.cos(th),np.sin(th)
for y in range(L):
    U[2*y,2*((y-1)%L)]+=C; U[2*y,2*((y+1)%L)+1]+=S; U[2*y+1,2*((y-1)%L)]+=-S; U[2*y+1,2*((y+1)%L)+1]+=C
D,g=doubled(U); n=2*L
start=np.zeros(2*n); start[0]=1.0                    # site 0, forward, sign +
Pr=np.linalg.matrix_power(D/g[0],N)@start; Q=np.linalg.matrix_power(U,N)@np.eye(n)[0]
rat=[np.log(np.cos(x)+np.sin(x))/x for x in (0.21,0.02,0.002)]
ok("1. 1+1: every column of the doubled step adds to cos+sin = %.6f (spread %.0e); g^N (P+ - P-) = signed path sum to %.1e; "
   "ln(cos+sin)/(a dt) = %.4f, %.4f, %.4f as the tick shrinks: the loss is e^{-a t}"
   %(g[0],np.ptp(g),np.abs(g[0]**N*(Pr[:n]-Pr[n:])-Q).max(),*rat), np.ptp(g)<1e-14 and np.abs(g[0]**N*(Pr[:n]-Pr[n:])-Q).max()<1e-12 and abs(rat[-1]-1)<2e-3)
# ---------- 2-4. 3+1 ----------
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4)
def coin_growth(A): return (np.abs(0.5*(I4+A))+np.abs(0.5*(I4-A))).sum(0)
th3=0.05; Mcoin=np.cos(th3)*I4+np.sin(th3)*T
gx,gy,gz,gm=coin_growth(Ax),coin_growth(Ay),coin_growth(Az),np.abs(Mcoin).sum(0)
ok("2. 3+1, per column: x-coin %s, y-coin %s, z-coin %s, flip %s: loss per tick 1/(4(cos+sin)) = 1/%.4f"
   %(gx,gy,gz,np.round(gm,4),4*gm[0]), np.allclose(gx,2) and np.allclose(gy,2) and np.allclose(gz,1) and np.allclose(gm,np.cos(th3)+np.sin(th3)))
Pp,Pm=0.5*(I4+Ax),0.5*(I4-Ax)
outs=[(sgn,i,abs(M[i,0])/2,np.sign(M[i,0])) for sgn,M in (("+x",Pp),("-x",Pm)) for i in range(4) if M[i,0]!=0]
ok("3. x-coin from counter 1 (forward): outcomes %s (step, lands on counter, probability, sign)"%[(s,i+1,p,int(z)) for s,i,p,z in outs],
   sorted((s,i,p,z) for s,i,p,z in outs)==sorted([("+x",0,.25,1),("+x",1,.25,1),("-x",0,.25,1),("-x",1,.25,-1)]))
# small periodic 3D lattice, 4 counters per site
Ls=5; sites=Ls**3; idx=lambda x,y,z: ((x%Ls)*Ls+(y%Ls))*Ls+(z%Ls)
def shift_coin(A,axis):
    W=np.zeros((4*sites,4*sites)); P1,P2=0.5*(I4+A),0.5*(I4-A)
    for x,y,z in itertools.product(range(Ls),repeat=3):
        s=idx(x,y,z); d=[0,0,0]; d[axis]=1; sp=idx(x+d[0],y+d[1],z+d[2]); sm=idx(x-d[0],y-d[1],z-d[2])
        W[4*sp:4*sp+4,4*s:4*s+4]+=P1; W[4*sm:4*sm+4,4*s:4*s+4]+=P2
    return W
Wt=np.kron(np.eye(sites),Mcoin)@shift_coin(Az,2)@shift_coin(Ay,1)@shift_coin(Ax,0)
D3,g3=doubled(Wt); Nt=6
st=np.zeros(8*sites); st[0]=1.0
Pr3=np.linalg.matrix_power(D3/g3[0],Nt)@st; Q3=np.linalg.matrix_power(Wt,Nt)@np.eye(4*sites)[0]
diff=Pr3[:4*sites]-Pr3[4*sites:]
ok("4. 5^3 lattice, 6 ticks: column sums of the whole tick %.4f (= 4(cos+sin) = %.4f, spread %.0e); (g)^N (P+ - P-) = the counters to %.1e; "
   "P+ + P- = %.3f while sum |P+ - P-| = %.2e"%(g3[0],4*gm[0],np.ptp(g3),np.abs(g3[0]**Nt*diff-Q3).max(),Pr3.sum(),np.abs(diff).sum()),
   np.ptp(g3)<1e-12 and abs(g3[0]-4*gm[0])<1e-12 and np.abs(g3[0]**Nt*diff-Q3).max()<1e-9)
best=np.inf
for perm in itertools.permutations(range(4)):
    for sg in itertools.product((1,-1),repeat=4):
        R=np.diag(sg)@np.eye(4)[list(perm)]
        best=min(best,(coin_growth(R@Ax@R.T)*coin_growth(R@Ay@R.T)*coin_growth(R@Az@R.T)).max())
ok("5. over all 384 relabellings by sign and order, the smallest growth of the three coins together is %.3f"%best, abs(best-4)<1e-12)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
