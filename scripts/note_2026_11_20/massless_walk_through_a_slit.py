"""Light as the walk with no flip rate, meeting an obstacle: a black screen with a slit (22 Nov 2026).  c = 1, tick = 1 site.
Two space dimensions (x across, z along; nothing depends on y); the eight counters at each site; one tick = step along x, then step along z
(the y step does nothing here), each step (1/2)(1 + A) from behind plus (1/2)(1 - A) from ahead.  No flip.
A pulse of light going up z, E along y, B = z^ x E, s = p = 0, meets a screen (all counters set to zero there) with a slit of width w.
The count that arrives on a line a distance L behind the screen is added up over the whole pulse, for three wavelengths.
Against it: the ordinary wave answer (a scalar wave, the same slit, the same pulse spectrum), by the angular-spectrum integral.
 1. the walk's pattern follows the wave's pattern (diffraction), for each wavelength
 2. the shorter the wavelength, the larger the share that lands straight behind the slit (the straight line comes back)
 3. with no screen the same pulse goes straight on and keeps its width
Writes slit_walk.npz for the figure.
"""
import numpy as np, sys, time
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m); sys.stdout.flush()
    if not c: fails.append(m)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Az=np.diag([1.,-1,-1,1]); Z4=np.zeros((4,4))
blk=lambda M: np.block([[M,Z4],[Z4,M]]); A8x,A8z=blk(Ax),blk(Az)
h=0.5
Nm=np.array([[h,0,0,0,0,0,-h,0],[0,0,h,0,h,0,0,0],[0,-h,0,0,0,0,0,h],[0,0,0,-h,0,-h,0,0],[0,0,0,-h,0,h,0,0],[0,h,0,0,0,0,0,h],[0,0,h,0,-h,0,0,0],[h,0,0,0,0,0,h,0]])
Ni=np.linalg.inv(Nm)                                   # n = Nm X ; n = (s, B_x, B_y, B_z | p, E_x, E_y, E_z)
def step(X,A,axis):
    Y=X@A.T; up=(X+Y)/2; dn=(X-Y)/2; out=np.zeros_like(X)
    if axis==0: out[1:]+=up[:-1]; out[:-1]+=dn[1:]
    else: out[:,1:]+=up[:,:-1]; out[:,:-1]+=dn[:,1:]
    return out
def run(lam,w=48,L=192,Nx=512,screen=True,cycles=5):
    k=2*np.pi/lam; Lp=int(cycles*lam); z0=10; zs=z0+Lp+6; zd=zs+L; Nz=zd+12
    x=np.arange(Nx)-Nx//2; z=np.arange(Nz)
    env_z=np.where((z>=z0)&(z<z0+Lp),np.sin(np.pi*(z-z0)/Lp)**2,0.0); taper=np.clip((Nx//2-np.abs(x))/40.0,0,1)**2
    Ey=taper[:,None]*(env_z*np.cos(k*(z-z0)))[None,:]
    n=np.zeros((Nx,Nz,8)); n[:,:,6]=Ey; n[:,:,1]=-Ey                      # E_y, and B = z^ x E = -x^ E_y
    X=n@Ni.T; I=np.zeros(Nx); leak=0.0; tot0=np.sum(X*X)
    slit=np.abs(x)<=w/2-0.5
    for t in range(zd-z0+Lp+24):
        X=step(X,A8x,0); X=step(X,A8z,1)
        if screen: X[~slit,zs:zs+2,:]=0.0
        I+=np.sum(X[:,zd,:]**2,axis=1)
    nn=X@Nm.T
    return x,I,dict(k=k,Lp=Lp,z0=z0,env=env_z,slit=slit,w=w,L=L,Nx=Nx)
def wave_reference(x,info):
    # pulse spectrum, then for each wave number the slit field carried a distance L by the angular-spectrum integral
    env=info['env']; Lp=info['Lp']; z0=info['z0']; k0=info['k']; Nx=info['Nx']; L=info['L']
    zz=np.arange(len(env)); sig=env*np.cos(k0*(zz-z0)); S=np.abs(np.fft.rfft(sig,8*len(sig)))**2; ks=2*np.pi*np.fft.rfftfreq(8*len(sig))
    keep=S>1e-3*S.max(); kx=2*np.pi*np.fft.fftfreq(Nx); ap=info['slit'].astype(float); Af=np.fft.fft(np.fft.ifftshift(ap)); I=np.zeros(Nx)
    for kk,wgt in zip(ks[keep],S[keep]):
        kz=np.sqrt((kk**2-kx**2).astype(complex)); U=np.fft.fftshift(np.fft.ifft(Af*np.exp(1j*kz*L))); I+=wgt*np.abs(U)**2
    return I
out={}; t0=time.time()
def case(lam,w,L,Nx):
    x,I,info=run(lam,w=w,L=L,Nx=Nx); R=wave_reference(x,info); I/=I.sum(); R/=R.sum(); inside=np.abs(x)<=w/2
    r=dict(x=x,I=I,R=R,inside=I[inside].sum(),inside_wave=R[inside].sum(),diff=np.sqrt(np.sum((I-R)**2)/np.sum(R**2)),F=w*w/(lam*L))
    print("      wavelength %2d sites, slit %d, distance %d (Fresnel number %.2f): share straight behind the slit: walk %.3f, wave %.3f; pattern difference %.3f   [%.0f s]"
          %(lam,w,L,r['F'],r['inside'],r['inside_wave'],r['diff'],time.time()-t0)); sys.stdout.flush(); return r
for lam in (8,16,32): out[lam]=case(lam,48,192,512)                     # the same slit and distance, three wavelengths
fine=case(16,96,384,1024)                                               # the wavelength-8 case with every length doubled (the tick halved)
ok("1. the walk's pattern is the wave's diffraction pattern: difference %.3f at 16 sites per wavelength; at 8 sites per wavelength %.3f, and the same case with the tick halved %.3f (the difference is the size of the tick)"
   %(out[16]['diff'],out[8]['diff'],fine['diff']), out[16]['diff']<0.06 and fine['diff']<0.06 and fine['diff']<0.5*out[8]['diff'])
ok("1b. the slit only 1.5 wavelengths wide (wavelength 32): difference %.3f (here the simple wave formula used for comparison is itself rough)"%out[32]['diff'], out[32]['diff']<0.10)
ok("2. same slit, same distance: share landing straight behind the slit %.3f, %.3f, %.3f for wavelengths 8, 16, 32: the shorter the wavelength, the straighter"%(out[8]['inside'],out[16]['inside'],out[32]['inside']), out[8]['inside']>out[16]['inside']>out[32]['inside'])
x,I0,info=run(16,screen=False); I0/=I0.sum(); flat=I0[np.abs(x)<80]
ok("3. no screen: the pulse arrives as it left, flat across the middle (largest deviation from flat %.4f of its level)"%(np.abs(flat-flat.mean()).max()/flat.mean()), np.abs(flat-flat.mean()).max()/flat.mean()<0.01)
np.savez('/mnt/user-data/outputs/scripts/note_2026_11_20/slit_walk.npz',x=out[8]['x'],I8=out[8]['I'],R8=out[8]['R'],I16=out[16]['I'],R16=out[16]['R'],I32=out[32]['I'],R32=out[32]['R'],w=48,L=192)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
