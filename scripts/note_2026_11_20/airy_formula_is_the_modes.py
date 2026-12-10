"""Is the Airy formula, read as a function of wavelength, just the modes between the plates, each with its own frequency (energy)?
(22 Nov 2026.)  Same 1+1 walk with no flip rate and the same count-keeping mirrors as airy_sum_amplitudes_or_counts.py:
(R, L) -> (t R + r L, -r R + t L), plates d sites apart, c = 1, tick = 1 site.   Airy: T(k) = t^4 / |1 + r^2 e^{2ikd}|^2.
 1. EXACT identity: T(k) = t^4/(1 - r^4) * sum over modes n of a Lorentzian 2g / (g^2 + (2kd - (2n+1)pi)^2), g = -ln r^2:
    the sum over round trips, resummed, is a sum over modes; mode n sits at k_n = (n + 1/2) pi / d (with these mirrors), width g/d
 2. the average of T over wavelength is t^4/(1 - r^4): the short-pulse number is the Airy curve averaged over the modes
 3. in the walk: one walker put between the plates leaks out; the count inside drops by r^4 per round trip (rate g/d per tick)
 4. in the walk: the frequencies in what leaks out are the modes: peaks at w_n = (n + 1/2) pi / d, equally spaced by pi/d,
    each with full width at half height g/d = the leak rate of 3 (width = 1/lifetime)
"""
import numpy as np
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
d=40; r2=0.8; r=np.sqrt(r2); t=np.sqrt(1-r2); g=-np.log(r2)
def airy(k): return t**4/np.abs(1+r2*np.exp(2j*k*d))**2
ks=np.linspace(0.3,0.9,4001); n=np.arange(-4000,4001)
lor=np.array([np.sum(2*g/(g**2+(2*k*d-(2*n+1)*np.pi)**2)) for k in ks])
err=np.max(np.abs(airy(ks)-t**4/(1-r2**2)*lor))
ok("1. Airy formula = t^4/(1 - r^4) x (sum of one Lorentzian per mode): largest difference %.1e on 4001 wavelengths (8001 modes kept)"%err, err<2e-5)
kk=np.linspace(0,np.pi/d,200001)[:-1]; av=np.mean(airy(kk))
ok("2. average of the Airy curve over one mode spacing = %.6f; t^4/(1 - r^4) = %.6f"%(av,t**4/(1-r2**2)), abs(av-t**4/(1-r2**2))<1e-6)
# 3, 4: one walker started between the plates
ticks=2*d*400; x1=10; x2=x1+d; N=x2+12
R=np.zeros(N); L=np.zeros(N); R[x1+1]=1.0; inside=[]; out=np.zeros(ticks)
for s in range(ticks):
    R[1:]=R[:-1].copy(); R[0]=0; L[:-1]=L[1:].copy(); L[-1]=0
    for xm in (x1,x2):
        a,b=R[xm],L[xm]; R[xm]=t*a+r*b; L[xm]=-r*a+t*b
    out[s]=R[x2+1]                                   # what has just come out on the right
    R[x2+2:]=0; L[:x1-1]=0                           # what is out is gone
    if (s+1)%(2*d)==0: inside.append(np.sum(R[x1:x2+1]**2)+np.sum(L[x1:x2+1]**2))
ratios=np.array(inside[1:12])/np.array(inside[:11])
ok("3. count between the plates after each round trip: ratio %.6f every time; r^4 = %.6f; rate per tick g/d = %.5f"%(ratios.mean(),r2**2,g/d),
   np.allclose(ratios,r2**2,atol=1e-9))
S=np.abs(np.fft.rfft(out))**2; w=2*np.pi*np.fft.rfftfreq(ticks)
peaks=[i for i in range(1,len(S)-1) if S[i]>S[i-1] and S[i]>S[i+1] and S[i]>0.5*S.max()]
wp=w[peaks][:8]; nn=np.round(wp*d/np.pi-0.5); gaps=np.diff(wp)
def fwhm(i):
    h=S[i]/2; a=i
    while S[a]>h: a-=1
    b=i
    while S[b]>h: b+=1
    wa=w[a]+(h-S[a])/(S[a+1]-S[a])*(w[a+1]-w[a]); wb=w[b-1]+(h-S[b-1])/(S[b]-S[b-1])*(w[b]-w[b-1]); return wb-wa
wid=np.array([fwhm(i) for i in peaks[:8]])
ok("4. frequencies in what leaks out: peaks at w d/pi = %s (modes n + 1/2); spacing %.5f = pi/d = %.5f; full width %.5f against g/d = %.5f"
   %(np.round(wp*d/np.pi,3),gaps.mean(),np.pi/d,wid.mean(),g/d),
   np.allclose(wp*d/np.pi,nn+0.5,atol=2e-3) and np.allclose(gaps,np.pi/d,atol=1e-4) and abs(wid.mean()-g/d)<0.03*g/d)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
