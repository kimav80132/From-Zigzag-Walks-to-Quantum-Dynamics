"""Review (18 Nov 2026: "correction terms can be removed by taking limits"): the additive tick of the earlier chat vs the product tick.
Both on a mode e^{i k.x}, P lines with loss, compared with the exact continuum evolution e^{tL} at t = 1.
 1. fixed smooth k: both converge to the continuum as h -> 0, both with error ~ h (same limit)
 2. over all lattice modes: the product tick (loss out) keeps lengths at every h; the additive one has modes growing by up to sqrt3 per tick,
    so over t = 1 rough modes grow like 3^{1/(2h)}: only matters for data that is not smooth on the scale h
"""
import numpy as np
from scipy.linalg import expm
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Gx=np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]],float); Gy=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,-1],[0,0,1,0]],float)
K=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0]],float); Z=np.zeros((4,4)); I4=np.eye(4); I8=np.eye(8)
off=lambda G: np.block([[Z,G],[G.T,Z]]); A=[off(Gx),off(Gy),np.block([[I4,Z],[Z,-I4]])]; T=np.block([[Z,K],[K,Z]]); Nm=T-A[2]
a=1.0
sh=lambda Ak,kk,h: 0.5*(I8+Ak)*np.exp(-1j*kk*h)+0.5*(I8-Ak)*np.exp(1j*kk*h)
def product_tick(k,h,loss=True): return ((I8+a*h*Nm) if loss else (np.cos(a*h)*I8+np.sin(a*h)*T))@sh(A[2],k[2],h)@sh(A[1],k[1],h)@sh(A[0],k[0],h)
def additive_tick(k,h):   # earlier chat: (1 -+ a tau) shift in z + a tau K + 1/2 differences sideways, nothing kept from the sides
    return (I8-a*h*A[2])@sh(A[2],k[2],h)+a*h*T+sum(-A[j]*0.5*(np.exp(1j*k[j]*h)-np.exp(-1j*k[j]*h)) for j in range(2))
k=np.array([0.9,-0.6,0.5]); L=-1j*sum(k[j]*A[j] for j in range(3))+a*Nm; ex=expm(L)
hs=(0.04,0.02,0.01,0.005)
ep=[np.abs(np.linalg.matrix_power(product_tick(k,h),round(1/h))-ex).max() for h in hs]
ea=[np.abs(np.linalg.matrix_power(additive_tick(k,h),round(1/h))-ex).max() for h in hs]
ok("1. smooth mode, t = 1, h = %s: product tick error %s, additive tick error %s: both -> 0 like h (same limit)"
   %(hs,["%.1e"%e for e in ep],["%.1e"%e for e in ea]), all(abs(ep[i]/ep[i+1]-2)<0.3 and abs(ea[i]/ea[i+1]-2)<0.3 for i in range(3)))
res=[]
for h in (0.1,0.05):
    gp=ga=0
    for kx in np.linspace(-np.pi/h,np.pi/h,17):
        for ky in np.linspace(-np.pi/h,np.pi/h,17):
            kv=np.array([kx,ky,0.3])
            gp=max(gp,np.abs(np.linalg.eigvals(product_tick(kv,h,loss=False))).max()); ga=max(ga,np.abs(np.linalg.eigvals(additive_tick(kv,0*h+h) if a==0 else additive_tick(kv,h))).max())
    res.append((h,gp,ga,ga**round(1/h)))
ok("2. largest growth per tick over all lattice modes: product tick (loss out) %.6f, %.6f; additive %.3f, %.3f; over t = 1 the additive one's worst mode grows %.0e, %.0e"
   %(res[0][1],res[1][1],res[0][2],res[1][2],res[0][3],res[1][3]), max(r[1] for r in res)<1+1e-12 and min(r[2] for r in res)>1.5)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
