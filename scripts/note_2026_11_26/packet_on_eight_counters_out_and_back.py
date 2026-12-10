"""packet_on_eight_counters_out_and_back.py
Question (28 Nov 2026): was the Born rule as "the walk out times the walk back" looked at when the walker is NOT static, in 3+1?
A packet on the eight counters X = (u, v), moving and spreading in all three directions (exact evolution, wave by wave, on a 20^3 grid).
Lines (draft IV.4 (1)): d_t u = -c A.grad u + a T u, the same for v. Walk back of a set: w = -T u (the block for III.8c). a = c = 1."""
import numpy as np
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1.,-1.,1.]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4)
a,c,N,Lbox=1.0,1.0,20,20.0
k1=2*np.pi*np.fft.fftfreq(N,d=Lbox/N); KX,KY,KZ=np.meshgrid(k1,k1,k1,indexing='ij'); om=np.sqrt(a*a+c*c*(KX**2+KY**2+KZ**2))
kA=KX[...,None,None]*Ax+KY[...,None,None]*Ay+KZ[...,None,None]*Az
G=-1j*c*kA+a*T                                        # on the wave exp(i k.x): the lines are d_t psi = G psi, psi = u + i v
Grev=+1j*c*kA+a*T                                     # the same lines with every shift reversed
def evolve(psi_k,t,Gm): return np.cos(om*t)[...,None]*psi_k+(np.sin(om*t)/om)[...,None]*np.einsum('...ij,...j->...i',Gm,psi_k)
def start(k0,width,half=True,seed=0):
    r=np.random.default_rng(seed); env=np.exp(-((KX-k0[0])**2+(KY-k0[1])**2+(KZ-k0[2])**2)/(2*width**2))
    psi=env[...,None]*(r.normal(size=4)+1j*r.normal(size=4))
    if half: psi=0.5*(psi+np.einsum('...ij,...j->...i',1j*G,psi)/om[...,None])      # the half that turns one way (III.8c): (1 + J G/omega)/2
    return psi/np.sqrt((np.abs(psi)**2).sum())
toX=lambda pk: np.fft.ifftn(pk,axes=(0,1,2))*np.sqrt(N**3)
k0=np.array([0.9,-0.6,1.2]); t=3.0
p0=start(k0,0.45); pt=evolve(p0,t,G); x0,xt=toX(p0),toX(pt)
u,v=xt.real,xt.imag; rho=(u*u+v*v).sum(-1)
# 1: the packet is not static
grid=np.arange(N)*Lbox/N; X_,Y_,Z_=np.meshgrid(grid,grid,grid,indexing='ij')
cen=lambda r_: np.array([np.angle((r_*np.exp(2j*np.pi*C/Lbox)).sum())*Lbox/(2*np.pi) for C in (X_,Y_,Z_)])
rho0=(np.abs(x0)**2).sum(-1); w2=(np.abs(p0)**2).sum(-1)
vel=np.array([(w2*c*c*K/om).sum() for K in (KX,KY,KZ)])
move=(cen(rho)-cen(rho0)+Lbox/2)%Lbox-Lbox/2
check("1 the packet is not static: in a time %.0f its centre moves by (%.2f, %.2f, %.2f), the mean of c^2 k/omega times t = (%.2f, %.2f, %.2f)"
      %(t,*move,*(vel*t)), np.allclose(move,vel*t,atol=0.15) and np.linalg.norm(move)>2)
# 2: the walk back of each set obeys the lines with every shift reversed
wb0=-np.einsum('ij,...j->...i',T,p0); wbt=-np.einsum('ij,...j->...i',T,pt)
err=np.abs(wbt-evolve(wb0,t,Grev)).max()
check("2 the walk back w = -T u (and -T v) of the moving packet obeys the same lines with every shift reversed, in all three directions "
      "(difference %.0e): it is the walk run backward, sideways steps included"%err, err<1e-12)
# 3: out times back = the count, at every point
wu,wv=-u@T.T,-v@T.T
prod=(u*(wu@T.T)).sum(-1)+(v*(wv@T.T)).sum(-1)
check("3 the walk out times the walk back, u.T w_u + v.T w_v, is the count u.u + v.v at every point of the grid (largest difference %.0e) and adds up to 1"
      %np.abs(prod-rho).max(), np.allclose(prod,rho,atol=1e-14) and np.isclose(rho.sum(),1))
# 4: the second pair is not the walk back
uv=2*(u*(v@T.T)).sum(-1); mean_a_om=(w2*a/om).sum()
check("4 the product of the two sets, 2 u.T v, adds up to %.3f in size, the mean of a/omega over the packet (%.3f), not to 1; point by point it is "
      "not the count (it differs by up to %.0f%% of the peak). The second set is not the walk back"%(abs(uv.sum()),mean_a_om,100*np.abs(np.abs(uv)-rho).max()/rho.max()),
      np.isclose(abs(uv.sum()),mean_a_om,atol=1e-10) and mean_a_om<0.75 and np.abs(np.abs(uv)-rho).max()/rho.max()>0.1)
# 5: at rest they are one
pr=start(np.zeros(3),0.12,seed=3); xr=toX(evolve(pr,t,G)); ur,vr=xr.real,xr.imag
ratio=abs(2*(ur*(vr@T.T)).sum())/((ur*ur+vr*vr).sum())
check("5 for a packet at rest (narrow about k = 0) the same ratio is %.3f: at rest the second set and the walk back give the same number"%ratio, ratio>0.97)
print("ALL PASS" if ok else "SOME FAILED")
