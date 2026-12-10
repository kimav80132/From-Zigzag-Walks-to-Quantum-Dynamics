"""walk_along_z_with_a_sideways_wave.py
Question (27 Nov 2026): can the walk be kept along z, in the plane (t, z), in 3+1? And what happens outside the light cone there?
Master IV.4b (F): the lines in the clock z,   c d_z Q = -A_z d_t Q - c A_zA_x d_x Q - c A_zA_y d_y Q + a A_zT Q.
Eight real counters X = (u, v); a sideways wave is Q = (cos phi + J sin phi) R(z,t), phi = k_x x + k_y y, so d_x Q = k_x J Q.
Then   c d_z R = -A_z d_t R + E R,   E = a A_zT - c (k_x A_zA_x + k_y A_zA_y) J."""
import numpy as np
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1.,-1.,1.]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); I4=np.eye(4); Z4=np.zeros((4,4)); I8=np.eye(8)
big=lambda M: np.block([[M,Z4],[Z4,M]]); J=np.block([[Z4,-I4],[I4,Z4]])
AX,AY,AZ,TT=big(Ax),big(Ay),big(Az),big(T)
a,c=1.3,1.0
E=lambda kx,ky: a*AZ@TT-c*(kx*AZ@AX+ky*AZ@AY)@J
fw=[0,3,4,7]; bw=[1,2,5,6]                           # A_z = +1 on these counters (forward), -1 on those (backward)
rng=np.random.default_rng(12); good1=good2=True; Ws={}
for trial in range(50):
    kx,ky=rng.normal(size=2)*2; Ek=E(kx,ky); ap=np.sqrt(a*a+c*c*(kx*kx+ky*ky))
    good1&=np.allclose(Ek,Ek.T) and np.allclose(Ek@Ek,ap*ap*I8) and np.allclose(Ek@AZ,-AZ@Ek)
    M=Ek[np.ix_(fw,bw)]; W=M/ap
    good2&=np.allclose(Ek[np.ix_(fw,fw)],0) and np.allclose(Ek[np.ix_(bw,bw)],0) and np.allclose(W@W.T,I4) and np.allclose(Ek[np.ix_(bw,fw)],M.T)
    Ws[trial]=(kx,ky,W)
check("1 for a sideways wave the lines along z are  c d_z R = -A_z d_t R + E R  with E symmetric, anticommuting with A_z, and E E = (a^2 + c^2 k^2): "
      "an exchange of forward and backward counters, of strength sqrt(a^2 + c^2 k^2)   (50 wave vectors)",good1)
check("2 E joins forward counters with backward ones only, through a rotation W of the four backward counters. In the counters (f, W b) the lines are "
      "c d_z f = -d_t f + a' b',  c d_z b' = +d_t b' + a' f  with a' = sqrt(a^2 + c^2 k^2): FOUR copies of the 1+1 walk in its own clock (III.5a (F)), "
      "every flip a gain. The walk stays in the plane (t, z), with a larger flip rate",good2)
W0=(E(0,0)[np.ix_(fw,bw)])/a; good3=True
for kx,ky,W in Ws.values():
    Rk=W0.T@W; k=np.hypot(kx,ky); th=np.arctan2(c*k,a)
    N=(Rk-np.cos(th)*I4)/np.sin(th)
    good3&=np.allclose(N@N,-I4) and np.allclose(N,-N.T)
check("3 the rotation depends on the wave: W(k) = W(0) (cos th + sin th N) with tan th = c k / a and N a quarter-turn set by the direction of k. "
      "Two different sideways waves need two different sets of backward counters",good3 and not np.allclose(Ws[0][2],Ws[1][2]))
E0=E(0,0)
check("4 with no sideways wave: a' = a and the lines are the 1+1 walk along z (IV.4b); with no flip rate (light): a' = c k, the sideways wave alone "
      "plays the flip rate",
      np.allclose(E0@E0,a*a*I8) and np.allclose((E(0.7,-0.4)-E0)@(E(0.7,-0.4)-E0),c*c*(0.49+0.16)*I8))
# a lattice run: the eight lines stepped in z on a sideways wave, against the four positive walks
h,n=0.01,300; kx,ky=1.7,-0.9; Ek=E(kx,ky); ap=np.sqrt(a*a+c*c*(kx*kx+ky*ky)); W=Ek[np.ix_(fw,bw)]/ap
size=2*n+1; R=np.zeros((8,size)); R[fw[0],n]=1.0; R[fw[2],n]=0.4
sh=np.array([1 if i in fw else -1 for i in range(8)])
Rr=R.copy()
for _ in range(n):
    Rr=np.array([np.roll(Rr[i],sh[i]) for i in range(8)]); Rr=Rr+h*(Ek@Rr)
f=np.zeros((4,size)); b=np.zeros((4,size)); f[0,n]=1.0; f[2,n]=0.4
for _ in range(n):
    f=np.array([np.roll(x,1) for x in f]); b=np.array([np.roll(x,-1) for x in b]); f,b=f+h*ap*b,b+h*ap*f
check("5 lattice, %d steps along z: the eight lines on the sideways wave equal the four positive walks turned back by W (difference %.1e); the positive "
      "walks never go negative (smallest entry %.1e) and their total has grown by (1 + a' h)^n = %.1f (it is %.1f; e^(a' z) = %.1f)"
      %(n,max(np.abs(Rr[fw]-f).max(),np.abs(Rr[bw]-W.T@b).max()),min(f.min(),b.min()),(1+ap*h)**n,(f.sum()+b.sum())/1.4,np.exp(ap*n*h)),
      np.allclose(Rr[fw],f,atol=1e-9) and np.allclose(Rr[bw],W.T@b,atol=1e-9) and min(f.min(),b.min())>=0 and abs((f.sum()+b.sum())/1.4/(1+ap*h)**n-1)<1e-9)
ks=np.array([0,1,10,100,1000.]); growth=np.sqrt(a*a+c*c*ks*ks)
check("6 the rate of growth along z, a' = sqrt(a^2 + c^2 k^2), has no upper limit as the sideways wave gets finer (k = 0, 1, 10, 100, 1000: %s): "
      "a point in x, y holds every k, so it cannot be stepped along z. Waves with omega^2 < a^2 + c^2 k^2 grow or decay along z; that is the region "
      "outside the cone"%np.round(growth,1),growth[-1]>999)
print("ALL PASS" if ok else "SOME FAILED")
