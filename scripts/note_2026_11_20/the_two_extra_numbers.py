"""What are the two extra numbers s and p, and what is the Dirac equation with a = 0? (step 1, 22 Nov 2026.)  c = 1.
psi = s + E.sigma + I B.sigma + I p.  The eight counters by name: F_t, F_x, F_y, F_z (forward) and B_t, B_x, B_y, B_z (backward) of IV.5a (H).
 1. the frame numbers are sums and differences over the time sense: s and the field B are the four sums (F_k + B_k)/2; p and the field E are the
    four differences (F_k - B_k)/2 (with the labels crossed, as IV.5b (1) has them)
 2. exchanging every forward counter with its backward partner keeps s and B and reverses E and p: it is gamma_0 psi gamma_0
 3. a = 0, waves going up z (sigma_3 psi = psi, rate w = +k): four of them: two are light (E_x, B_y) and (E_y, -B_x); one is (s, E_z); one is (p, B_z)
 4. Part III's walk along z rides on exactly the last two: forward carrier 1 + sigma_3 = (s, E_z), backward carrier (1 - sigma_3) I sigma_3 = (B_z, -p)
 5. a = 0 as "Maxwell with sources": div E = -d_t s, d_t E = curl B - grad s (charge -d_t s, current grad s), the same for B with p; each of the eight
    obeys the wave equation
"""
import numpy as np
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
rng=np.random.default_rng(6)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4)
s_=[Ax,Ay,Az]; I=Ax@Ay@Az; B8=[I4,I@Ax,I@Ay,I@Az,I,Ax,Ay,Az]; co=lambda M: np.array([np.trace(Bk.T@M)/4 for Bk in B8]); Mof=lambda n: sum(n[i]*B8[i] for i in range(8))
h=0.5
Nm=np.array([[h,0,0,0,0,0,-h,0],[0,0,h,0,h,0,0,0],[0,-h,0,0,0,0,0,h],[0,0,0,-h,0,-h,0,0],[0,0,0,-h,0,h,0,0],[0,h,0,0,0,0,0,h],[0,0,h,0,-h,0,0,0],[h,0,0,0,0,0,h,0]])
# named counters y = (F_t,F_x,F_y,F_z,B_t,B_x,B_y,B_z) from X = (u1..u4, v1..v4): F_t=u1, F_x=v1, F_y=v4, F_z=-u4, B_t=-v3, B_x=u3, B_y=-u2, B_z=-v2
P=np.zeros((8,8)); P[0,0]=1; P[1,4]=1; P[2,7]=1; P[3,3]=-1; P[4,6]=-1; P[5,2]=1; P[6,1]=-1; P[7,5]=-1          # y = P X
NY=Nm@np.linalg.inv(P)                                                                                               # n = NY y ; n = (s, B_x,B_y,B_z | p, E_x,E_y,E_z)
names=["F_t","F_x","F_y","F_z","B_t","B_x","B_y","B_z"]; labels=["s  ","B_x","B_y","B_z","p  ","E_x","E_y","E_z"]
for r in range(8):
    print("      %s = "%labels[r]+" ".join("%+.1f %s"%(NY[r,c],names[c]) for c in range(8) if abs(NY[r,c])>1e-12))
sums=all(sorted(np.nonzero(np.abs(NY[r])>1e-12)[0]%4)[0]==sorted(np.nonzero(np.abs(NY[r])>1e-12)[0]%4)[1] and np.isclose(NY[r][np.abs(NY[r])>1e-12][0],NY[r][np.abs(NY[r])>1e-12][1]) for r in range(4))
difs=all(np.isclose(NY[r][np.abs(NY[r])>1e-12][0],-NY[r][np.abs(NY[r])>1e-12][1]) and (np.nonzero(np.abs(NY[r])>1e-12)[0][1]-np.nonzero(np.abs(NY[r])>1e-12)[0][0])==4 for r in range(4,8))
ok("1. s, B_x, B_y, B_z are each half the SUM of a forward counter and its own backward partner; p, E_x, E_y, E_z are each half a DIFFERENCE of such a pair", sums and difs)
swap=np.block([[np.zeros((4,4)),np.eye(4)],[np.eye(4),np.zeros((4,4))]]); Sw=NY@swap@np.linalg.inv(NY)
g0=lambda M: T@M@np.linalg.inv(T); G0=np.array([co(g0(Bk)) for Bk in B8]).T
ok("2. exchanging F_k with B_k for all four: on (s, B | p, E) it is diag%s, and that is gamma_0 psi gamma_0 (%.0e)"%(tuple(np.round(np.diag(Sw)).astype(int)),np.abs(Sw-G0).max()),
   np.allclose(Sw,np.diag([1,1,1,1,-1,-1,-1,-1])) and np.allclose(Sw,G0))
up=[(I4+Az)@M for M in (I4,I@Az,Ax,Ay)]; txt=[]
for M in up:
    c=co(M); txt.append(" + ".join("%s%s"%("" if c[i]>0 else "-",labels[i].strip()) for i in range(8) if abs(c[i])>1e-12))
rank=np.linalg.matrix_rank(np.array([co(M) for M in up])); allup=all(np.allclose(Az@M,M) for M in up)
ok("3. the four waves going up z (sigma_3 psi = psi, rank %d): %s"%(rank," ; ".join(txt)), rank==4 and allup)
ep=I4+Az; em=(I4-Az)@(I@Az); c1,c2=co(ep),co(em)
ok("4. Part III's carriers: 1 + sigma_3 = %s; (1 - sigma_3) I sigma_3 = %s"%(" + ".join(labels[i].strip() for i in range(8) if abs(c1[i])>1e-12)," , ".join(("%+d "%round(c2[i]))+labels[i].strip() for i in range(8) if abs(c2[i])>1e-12)),
   set(np.nonzero(np.abs(c1)>1e-12)[0])=={0,7} and set(np.nonzero(np.abs(c2)>1e-12)[0])=={3,4})
k=rng.normal(size=3); G=np.array([co(-1j*sum(k[q]*s_[q] for q in range(3))@Bk) for Bk in B8]).T
ok("5. a = 0: every one of the eight obeys the wave equation, generator squared = -k^2 (%.0e)"%np.abs(G@G+(k@k)*np.eye(8)).max(), np.abs(G@G+(k@k)*np.eye(8)).max()<1e-13)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
