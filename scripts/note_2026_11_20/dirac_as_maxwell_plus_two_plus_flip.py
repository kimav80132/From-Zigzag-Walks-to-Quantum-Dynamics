"""The Dirac equation written as Maxwell's equations with two more numbers and a flip (for step 1, 21-22 Nov 2026).  c = 1.
psi = s + E.sigma + I B.sigma + I p (eight real numbers: scalar s, E, B, pseudoscalar p); sigma_k = A_k, I = omega; axis 3 as in Hestenes.
Equation: d_t psi = -sigma.grad psi - a (gamma_0 psi gamma_0) I sigma_3.
 1. the streaming part, by components:  d_t E = curl B - grad s,  d_t B = -curl E - grad p,  d_t s = -div E,  d_t p = -div B
 2. the flip part, by components:       d_t E = -a E x z - a p z, d_t B = +a B x z - a s z, d_t s = +a B_3,    d_t p = +a E_3
 3. so with s = p = 0 and a = 0 it is Maxwell; the flip turns the parts of E and B across the axis (opposite ways) and trades the parts along the
    axis with the two extra numbers; a field with E_3 = B_3 = 0 everywhere and s = p = 0 keeps s = p = 0
 4. every one of the eight numbers obeys d_t^2 = laplacian - a^2 (on a wave: w^2 = k^2 + a^2)
"""
import numpy as np
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
rng=np.random.default_rng(4)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4)
s_=[Ax,Ay,Az]; I=Ax@Ay@Az; B8=[I4,I@Ax,I@Ay,I@Az,I,Ax,Ay,Az]
co=lambda M: np.array([np.trace(Bk.T@M)/4 for Bk in B8]); mk=lambda s,E,B,p: s*I4+sum(E[k]*s_[k]+B[k]*(I@s_[k]) for k in range(3))+p*I
parts=lambda M: (co(M)[0],co(M)[5:8],co(M)[1:4],co(M)[4]); g0=lambda M: T@M@np.linalg.inv(T); z=np.array([0,0,1.])
w=0
for _ in range(20):
    s,p=rng.normal(size=2); E,B,k=rng.normal(size=3),rng.normal(size=3),rng.normal(size=3)
    # streaming on a wave e^{ik.x}: -sigma.grad -> -i (k.sigma) psi ; components of (k.sigma) psi
    M=sum(k[q]*s_[q] for q in range(3))@mk(s,E,B,p); s2,E2,B2,p2=parts(M)
    # -i k.sigma psi should be: d_t E = i k x B - i k s ; d_t B = -i k x E - i k p ; d_t s = -i k.E ; d_t p = -i k.B   (grad -> i k)
    w=max(w,np.abs(-E2-(np.cross(k,B)-k*s)).max(),np.abs(-B2-(-np.cross(k,E)-k*p)).max(),abs(-s2+k@E),abs(-p2+k@B))
ok("1. streaming: d_t E = curl B - grad s, d_t B = -curl E - grad p, d_t s = -div E, d_t p = -div B (20 random waves, %.0e)"%w, w<1e-13)
w=0
for _ in range(20):
    s,p=rng.normal(size=2); E,B=rng.normal(size=3),rng.normal(size=3); F=-g0(mk(s,E,B,p))@(I@Az); s2,E2,B2,p2=parts(F)
    w=max(w,np.abs(E2-(-np.cross(E,z)-p*z)).max(),np.abs(B2-(np.cross(B,z)-s*z)).max(),abs(s2-B[2]),abs(p2-E[2]))
ok("2. flip: d_t E = -a E x z - a p z, d_t B = +a B x z - a s z, d_t s = +a B_3, d_t p = +a E_3 (%.0e)"%w, w<1e-13)
op=lambda f: np.array([co(f(Bk)) for Bk in B8]).T; k=rng.normal(size=3); a=0.7
G=op(lambda M: -1j*sum(k[q]*s_[q] for q in range(3))@M)+a*op(lambda M: -g0(M)@(I@Az))
ok("4. the whole generator squared = -(k^2 + a^2) on all eight (%.0e)"%np.abs(G@G+(k@k+a*a)*np.eye(8)).max(), np.abs(G@G+(k@k+a*a)*np.eye(8)).max()<1e-13)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
