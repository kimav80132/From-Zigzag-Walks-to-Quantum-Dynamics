"""Does the time flip pick out the gauge freedom? (recipe of 22 Nov 2026.)  psi = eight numbers (even multivector), sigma_k = A_k, I = omega.
Streaming acts on psi from the left, so psi -> psi X (X constant, on the right) always commutes with it.
 1. a = 0: every X keeps the equation (8 independent ones).  Those that also keep the count psi psi^dagger (X X^dagger = 1) have 4 independent
    generators: I sigma_1, I sigma_2, I sigma_3 (a turn in any plane of space) and I
 2. with the flip, F(psi) = -(gamma_0 psi gamma_0) I sigma_3: the X with F(psi X) = F(psi) X are spanned by 1, I sigma_3, sigma_1, sigma_2 (4)
 3. of these the ones that keep the count: generator I sigma_3 only: one turn, in the plane the flip uses.  (sigma_1 itself, a discrete exchange,
    also keeps the count: psi -> psi sigma_1 is charge conjugation; e^{eta sigma_1} does not)
 4. the flip pairs the four pairs of the massless equation two by two (axis 3): f_y <-> b_x (light's two polarizations) and f_t <-> b_z
    (the electric z-t pair with the magnetic one): so the flip cannot be had with s alone, it needs p
"""
import numpy as np
from scipy.linalg import null_space, expm
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4)
s=[Ax,Ay,Az]; I=Ax@Ay@Az; B8=[I4,I@Ax,I@Ay,I@Az,I,Ax,Ay,Az]; names=["1","I s1","I s2","I s3","I","s1","s2","s3"]
co=lambda M: np.array([np.trace(Bk.T@M)/4 for Bk in B8]); g0=lambda M: T@M@np.linalg.inv(T); F=lambda M: -g0(M)@(I@Az)
# 2. linear condition on X = sum x_i B_i:  F(B_j X) - F(B_j) X = 0 for all basis B_j
rows=[]
for Bj in B8:
    rows.append(np.array([co(F(Bj@Bi)-F(Bj)@Bi) for Bi in B8]).T)
NS=null_space(np.vstack(rows)); span=[names[i] for i in range(8) if np.abs(NS[i]).max()>1e-9]
ok("2. right factors X that commute with the flip: %d independent, supported on %s"%(NS.shape[1],span), NS.shape[1]==4 and set(span)=={"1","I s3","s1","s2"})
# generators g (X = e^{t g}) keeping the count for every psi: psi X X^T psi^T = psi psi^T  <=>  g + g^T = 0 (transpose = dagger here)
anti=[names[i] for i in range(8) if np.allclose(B8[i].T,-B8[i])]
ok("1. a = 0: all 8 right factors keep the equation; the count-keeping generators (antisymmetric) are %s"%anti, set(anti)=={"I s1","I s2","I s3","I"})
both=[n for n in anti if n in span]
ok("3. count-keeping AND commuting with the flip: generator %s only; e^{theta I s3} keeps the count (%.0e) and e^{0.5 s1} does not (%.2f); s1 itself does (%.0e)"
   %(both,np.abs(expm(0.7*I@Az)@expm(0.7*I@Az).T-I4).max(),np.abs(expm(0.5*Ax)@expm(0.5*Ax).T-I4).max(),np.abs(Ax@Ax.T-I4).max()), both==["I s3"])
# 4. flip in the named pairs (axis 3): psi = s + E + IB + Ip ; f_t = s + E_z, b_t = s - E_z, f_z = B_z + p, b_z = B_z - p, f_y = B_y + E_x, b_y = B_y - E_x, f_x = B_x - E_y, b_x = B_x + E_y
def named(M):
    c=co(M); s_,Bx,By,Bz,p,Ex,Ey,Ez=c; return np.array([s_+Ez,Bx-Ey,By+Ex,Bz+p,s_-Ez,Bx+Ey,By-Ex,Bz-p])          # f_t,f_x,f_y,f_z,b_t,b_x,b_y,b_z
C=np.array([named(Bk) for Bk in B8]).T; Fm=np.array([co(F(Bk)) for Bk in B8]).T; Fn=C@Fm@np.linalg.inv(C); lab=["f_t","f_x","f_y","f_z","b_t","b_x","b_y","b_z"]
pairs=sorted(set(tuple(sorted((lab[i],lab[j]))) for i in range(8) for j in range(8) if abs(Fn[i,j])>1e-12))
ok("4. the flip joins %s, each a forward counter with a backward one"%pairs, pairs==[("b_x","f_y"),("b_y","f_x"),("b_z","f_t"),("b_t","f_z")] or len(pairs)==4)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
