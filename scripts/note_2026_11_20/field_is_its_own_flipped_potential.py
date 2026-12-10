"""Idea (22 Nov 2026): forward- and backward-in-time polarizations; "the generator of time translations plus a reflection at a rate a",
starting from the usual EM setup (potential -> field, gauge part s).   c = 1.
Field from potentials, with an electric potential (phi, A) and a magnetic one (chi, C):
    s = d_t phi + div A,   E = -grad phi - d_t A - curl C,   B = curl A - grad chi - d_t C,   p = d_t chi + div C
 1. these definitions are one operator: psi = (d_t - sigma.grad) Pi~, with Pi~ = D_t Pi (D_t = the coefficients of d_t above): D_j = -sigma_j D_t
 2. THEOREM (for any flip Fl with Fl^2 = -1 that anticommutes with the three sigma_j on the left):
    if psi obeys d_t psi = -sigma.grad psi + a Fl psi, then psi is the field of the potential  Pi = -(1/a) D_t^-1 Fl psi.
    Checked as matrix identities (D_j L = D_t L sigma_j and a D_t L Fl = 1) for Hestenes's flip and for the "own partner" flip
 3. the own-partner flip (gamma_0 psi gamma_0 sigma_3 up to sign: joins each forward counter to its own backward partner): the potentials are
    phi = E_z/a, A_z = s/a, and the rest printed
 4. 1+1 along z, the pair (f_t, b_t): the two lines d_t f = -d_z f + a b, d_t b = +d_z b - a f are exactly
    "f is the field of the potential phi - A_z = -b/a" and "b is the field of the potential phi + A_z = f/a"
"""
import numpy as np
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4)
s_=[Ax,Ay,Az]; I=Ax@Ay@Az; B8=[I4,I@Ax,I@Ay,I@Az,I,Ax,Ay,Az]          # order of the eight numbers: (s, B_x, B_y, B_z, p, E_x, E_y, E_z)
co=lambda M: np.array([np.trace(Bk.T@M)/4 for Bk in B8]); g0=lambda M: T@M@np.linalg.inv(T)
op=lambda f: np.array([co(f(Bk)) for Bk in B8]).T
Sg=[op(lambda M,S=S: S@M) for S in s_]                                 # left multiplication by sigma_j on the eight numbers
# potentials Pi = (phi, A_x, A_y, A_z, chi, C_x, C_y, C_z); field rows in the order (s, B, p, E)
eps=np.zeros((3,3,3)); eps[0,1,2]=eps[1,2,0]=eps[2,0,1]=1; eps[0,2,1]=eps[2,1,0]=eps[1,0,2]=-1
iS,iB,iP,iE=0,[1,2,3],4,[5,6,7]; jphi,jA,jchi,jC=0,[1,2,3],4,[5,6,7]
Dt=np.zeros((8,8)); Dt[iS,jphi]=1; Dt[iP,jchi]=1
for q in range(3): Dt[iE[q],jA[q]]=-1; Dt[iB[q],jC[q]]=-1
Dj=[]
for j in range(3):
    D=np.zeros((8,8)); D[iS,jA[j]]=1; D[iP,jC[j]]=1; D[iE[j],jphi]=-1; D[iB[j],jchi]=-1
    for q in range(3):
        for r in range(3):
            D[iB[q],jA[r]]+=eps[q,j,r]; D[iE[q],jC[r]]+=-eps[q,j,r]      # (curl A)_q = eps_qjr d_j A_r ; -(curl C)_q
    Dj.append(D)
e1=max(np.abs(Dj[j]+Sg[j]@Dt).max() for j in range(3))
ok("1. the definitions of s, E, B, p from the two potentials are one operator: D_j = -sigma_j D_t for j = x, y, z (%.0e); D_t is invertible (det %+.0f)"%(e1,np.linalg.det(Dt)), e1<1e-14)
flips={"Hestenes's flip, -(g0 psi g0) I sigma_3":op(lambda M: -g0(M)@(I@Az)),"the own-partner flip, (g0 psi g0) sigma_3":op(lambda M: g0(M)@Az)}
a=0.7; Ls={}
for name,Fl in flips.items():
    L=-np.linalg.inv(Dt)@Fl/a; Ls[name]=L
    c1=max(np.abs(Dj[j]@L-Dt@L@Sg[j]).max() for j in range(3)); c2=np.abs(a*Dt@L@Fl-np.eye(8)).max()
    c0=max(np.abs(Fl@Fl+np.eye(8)).max(),max(np.abs(Fl@S+S@Fl).max() for S in Sg))
    # direct test on a mode: psi solves the equation with rate w; field of the potential L psi equals psi
    k=np.array([0.4,-0.3,0.5]); G=-1j*sum(k[q]*Sg[q] for q in range(3))+a*Fl; w_,V=np.linalg.eig(G); psi=V[:,0]; lam=w_[0]
    field=(lam*Dt+1j*sum(k[q]*Dj[q] for q in range(3)))@(L@psi)
    ok("2. %s: Fl^2 = -1 and anticommutes with sigma_j (%.0e); D_j L = D_t L sigma_j (%.0e), a D_t L Fl = 1 (%.0e); on a mode the field of the potential L psi is psi (%.0e)"
       %(name,c0,c1,c2,np.abs(field-psi).max()), c0<1e-14 and c1<1e-14 and c2<1e-14 and np.abs(field-psi).max()<1e-13)
lab=["s","B_x","B_y","B_z","p","E_x","E_y","E_z"]; pl=["phi","A_x","A_y","A_z","chi","C_x","C_y","C_z"]; L=Ls["the own-partner flip, (g0 psi g0) sigma_3"]*a
txt=[]
for r in range(8):
    j=np.nonzero(np.abs(L[r])>1e-12)[0]; txt.append("%s = %s%s/a"%(pl[r],"-" if L[r,j[0]]<0 else "",lab[j[0]]))
print("      own-partner flip, the potentials: "+", ".join(txt))
ok("3. phi = E_z/a and A_z = s/a (the potential's time part is the field along the motion; its part along the motion is the gauge quantity s)", txt[0]=="phi = E_z/a" and txt[3]=="A_z = s/a")
# 4. 1+1: f = s + E_z, b = s - E_z with phi = E_z/a, A_z = s/a: phi - A_z = -b/a, phi + A_z = f/a ; lines of the own-partner flip on (f, b)
Fl=flips["the own-partner flip, (g0 psi g0) sigma_3"]; C=np.zeros((2,8)); C[0,0]=1; C[0,7]=1; C[1,0]=1; C[1,7]=-1      # f, b from (s, E_z)
sub=np.zeros((8,2)); sub[0]=[0.5,0.5]; sub[7]=[0.5,-0.5]                                                              # (s, E_z) from (f, b)
K=C@Fl@sub; adv=C@Sg[2]@sub
ok("4. on (f_t, b_t): advance along z = diag%s and flip = %s: d_t f = -d_z f + a b, d_t b = +d_z b - a f; so (d_t + d_z) f = a b and (d_t - d_z) b = -a f, i.e. b = field of phi + A_z = f/a and f = field of phi - A_z = -b/a"
   %(tuple(np.round(np.diag(adv)).astype(int)),K.round(12).tolist()), np.allclose(adv,np.diag([1,-1])) and np.allclose(K,[[0,1],[-1,0]]))
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
