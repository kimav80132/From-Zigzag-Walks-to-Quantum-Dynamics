"""Does Dirac behave like the simulated reading? (18 Nov 2026)  Compare the lattice walk's reading with the continuum lines
d_t y = -c A.grad y + a T y (exact on every Fourier mode: e^{tG} = cos(wt) + sin(wt)/w G, w^2 = a^2 + c^2 k^2, since G^2 = -w^2), same start.
h = c = tau = 1, a tau = 0.15, box 64^3 periodic.
 1. G^2 = -w^2 on random modes (T anticommutes with A_x, A_y, A_z)
 2. Gaussian start on F_t, width sigma = 2, 4 steps: lattice vs continuum after 24 ticks (relative L2 difference)
 3. spread along z: rms grows in proportion to t at late times (ballistic) for both; the walkers' cloud grows as sqrt t
 4. start on F_t: d<z>/dt = c <A_z> = c at t = 0 for the continuum (the lean toward +z is Dirac's), and <z>(t) lattice vs continuum
 5. causality test: weight beyond ct + 3 sigma vs the start's weight beyond 3 sigma; continuum obeys it, lattice leaks, less as sigma/h grows
"""
import numpy as np
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Gx=np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]],float); Gy=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,-1],[0,0,1,0]],float)
K=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,1],[0,0,-1,0]],float); Z=np.zeros((4,4)); I8=np.eye(8)
off=lambda G: np.block([[Z,G],[G.T,Z]])
A=[off(Gx),off(Gy),np.diag([1.,1,1,1,-1,-1,-1,-1])]; T=np.block([[Z,K],[K,Z]]); a=0.15
rng=np.random.default_rng(0)
e=0
for _ in range(5):
    k=rng.normal(size=3); G=-1j*sum(k[j]*A[j] for j in range(3))+a*T; e=max(e,np.abs(G@G+(a*a+k@k)*I8).max())
ok("1. G^2 = -(a^2 + k^2) to %.0e"%e, e<1e-12)
L=64; x=np.arange(L)-L//2; X,Y,Zc=np.meshgrid(x,x,x,indexing='ij'); k1=2*np.pi*np.fft.fftfreq(L)
KX,KY,KZ=np.meshgrid(k1,k1,k1,indexing='ij'); kk=[KX.ravel(),KY.ravel(),KZ.ravel()]; M=KX.size
def tick(yk):                                     # IV.10's tick on modes: coin_j = cos(k_j) - i sin(k_j) A_j, then flip
    for j in range(3):
        yk=np.cos(kk[j])[:,None]*yk-1j*np.sin(kk[j])[:,None]*(yk@A[j].T)
    return np.cos(a)*yk+np.sin(a)*(yk@T.T)
w=np.sqrt(a*a+kk[0]**2+kk[1]**2+kk[2]**2)
def cont(yk0,t):
    Gy_=-1j*sum(kk[j][:,None]*(yk0@A[j].T) for j in range(3))+a*(yk0@T.T)
    return np.cos(w*t)[:,None]*yk0+(np.sin(w*t)/w)[:,None]*Gy_
def toreal(yk): return np.stack([np.fft.ifftn(yk[:,i].reshape(L,L,L)) for i in range(8)])
def tok(y): return np.stack([np.fft.fftn(y[i]).ravel() for i in range(8)],axis=1)
R=np.sqrt(X**2+Y**2+Zc**2); N=24; out={}
for sig in (2.0,4.0,6.0):
    y0=np.zeros((8,L,L,L)); y0[0]=np.exp(-(X**2+Y**2+Zc**2)/(4*sig**2)); y0/=np.sqrt((y0**2).sum())
    yk=tok(y0); yk0=yk.copy(); rz_l=[]; rz_c=[]; mz_l=[]; mz_c=[]
    for n in range(1,N+1):
        yk=tick(yk); yl=toreal(yk); yc=toreal(cont(yk0,n))
        dl=(np.abs(yl)**2).sum(0); dc=(np.abs(yc)**2).sum(0)
        rz_l.append(np.sqrt((dl*Zc**2).sum()/dl.sum())); rz_c.append(np.sqrt((dc*Zc**2).sum()/dc.sum()))
        mz_l.append((dl*Zc).sum()/dl.sum()); mz_c.append((dc*Zc).sum()/dc.sum())
    diff=np.sqrt((np.abs(yl-yc)**2).sum()/(np.abs(yc)**2).sum()); ddiff=np.abs(dl-dc).sum()/dc.sum()
    outside=lambda d: d[R>N+3*sig].sum()/d.sum()
    d0=(y0**2).sum(0); init=d0[R>3*sig].sum()/d0.sum()
    out[sig]=dict(init=init,diff=diff,ddiff=ddiff,rz_l=rz_l,rz_c=rz_c,mz_l=mz_l,mz_c=mz_c,out_l=outside(dl),out_c=outside(dc),dl=dl,dc=dc,imag=np.abs(yl.imag).max())
d2,d4,d6=out[2.0],out[4.0],out[6.0]
ok("2. Gaussian start on F_t, 24 ticks, sigma = 2, 4, 6: densities differ by %.3f, %.3f, %.3f (sum |difference| / total); "
   "amplitudes by %.3f, %.3f, %.3f (L2; a phase drift: the lattice frequency is not exactly sqrt(a^2+k^2)); readings real (imag %.0e)"
   %(d2['ddiff'],d4['ddiff'],d6['ddiff'],d2['diff'],d4['diff'],d6['diff'],d4['imag']), d6['ddiff']<d4['ddiff']<d2['ddiff'] and d6['diff']<d4['diff']<d2['diff'])
sl=lambda r: (r[-1]-r[-7])/6
ok("3. rms z, sigma = 4: continuum %s, lattice %s at ticks 6, 12, 18, 24; late slope (steps per tick) %.3f vs %.3f: linear in t; "
   "walkers' cloud sqrt(24) = %.2f"%(np.round([d4['rz_c'][i] for i in (5,11,17,23)],2),np.round([d4['rz_l'][i] for i in (5,11,17,23)],2),
   sl(d4['rz_c']),sl(d4['rz_l']),np.sqrt(24)), abs(sl(d4['rz_c'])-sl(d4['rz_l']))<0.05)
v0=(d4['mz_c'][0])/1.0
ok("4. <z> after 1 tick: continuum %.3f, lattice %.3f (start velocity c <A_z> = c); <z> at tick 24: continuum %.2f, lattice %.2f"
   %(d4['mz_c'][0],d4['mz_l'][0],d4['mz_c'][-1],d4['mz_l'][-1]), abs(d4['mz_c'][0]-1)<0.05)
ok("5. causality: weight beyond r = ct + 3 sigma cannot exceed the start's weight beyond 3 sigma (%.1e, %.1e, %.1e for sigma = 2, 4, 6); "
   "continuum %.1e, %.1e, %.1e; lattice %.1e, %.1e, %.1e: the lattice has more weight past the cone than the continuum (at sigma = 2 just over the bound), and the gap closes as sigma/h grows"
   %(d2['init'],d4['init'],d6['init'],d2['out_c'],d4['out_c'],d6['out_c'],d2['out_l'],d4['out_l'],d6['out_l']),
   all(out[s_]['out_c']<=out[s_]['init']*1.001 for s_ in out) and d6['out_l']/d6['init']<d4['out_l']/d4['init']<d2['out_l']/d2['init'])
np.savez('/tmp/claude-0/-home-claude/d9c778fa-0f08-5e0b-b729-27e49bb1e256/scratchpad/vsdirac.npz',**{f'{k}_{int(s)}':v for s,dd in out.items() for k,v in dd.items() if k not in ('dl','dc')},
         dl4=d4['dl'].sum(1),dc4=d4['dc'].sum(1),dl2=d2['dl'].sum(1),dc2=d2['dc'].sum(1))
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
