"""Does the Airy (Fabry-Perot) sum show that waves have to be superposed, and is classical optics the same situation as the walk's
"add the amounts, then square"? (22 Nov 2026.)   1+1, no flip rate, tick = 1 site, c = 1.
Two counters per site: R (going right) and L (going left).  Two partial mirrors, each a partial flip that keeps the count:
(R, L) -> (t R + r L, -r R + t L), t = cos(theta), r = sin(theta); they are d sites apart.
The pieces that come out on the far side: the one that went straight through, the one that made one round trip, two round trips, ...
with amounts t^2 (-r^2)^m (and a delay of 2 d m ticks).
 1. SHORT pulse (shorter than a round trip): the pieces come out one after another and do not overlap.  The count in piece m is t^4 r^(4m);
    the total is t^4/(1 - r^4), the same for every wavelength: the COUNTS add
 2. LONG pulse (many round trips long): the pieces overlap, and what comes out is the square of the SUM of the amounts,
    t^4 / |1 + r^2 e^{2ikd}|^2 (the Airy formula for these mirrors): all of it at one wavelength, a small share at another
 3. the same walk and the same mirrors in 1 and 2; only whether the pieces overlap differs
 4. the sum of the amounts is one resonance curve; its peaks are at e^{2ikd} = -1, where the closed round trip adds up in step: the modes
"""
import numpy as np
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
th=np.pi/4; t,r=np.cos(th),np.sin(th); d=40
def run(pulse_len,k,ticks=None):
    x1=pulse_len+60; x2=x1+d; ticks=ticks or (pulse_len+60+d+2*d*45); N=x2+ticks+20
    R=np.zeros(N); L=np.zeros(N); xs=np.arange(N); inside=(xs>=20)&(xs<20+pulse_len)
    R[inside]=np.sin(np.pi*(xs[inside]-20)/pulse_len)**2*np.cos(k*(xs[inside]-20)); tot=np.sum(R**2); spec_in=R.copy()
    for _ in range(ticks):
        R[1:]=R[:-1].copy(); R[0]=0; L[:-1]=L[1:].copy(); L[-1]=0
        for xm in (x1,x2):
            a,b=R[xm],L[xm]; R[xm]=t*a+r*b; L[xm]=-r*a+t*b
    return R,L,x1,x2,tot,spec_in,ticks
def airy(kk): return t**4/np.abs(1+r**2*np.exp(2j*kk*d))**2
def predicted(spec_in):
    S=np.abs(np.fft.rfft(spec_in,8*len(spec_in)))**2; ks=2*np.pi*np.fft.rfftfreq(8*len(spec_in)); return np.sum(S*airy(ks))/np.sum(S)
k_res=11*np.pi/(2*d); k_off=12*np.pi/(2*d)                       # e^{2ikd} = -1 (in step) and = +1 (out of step)
# 1. short pulse
out={}
for name,k in (("in step",k_res),("out of step",k_off)):
    R,L,x1,x2,tot,_,ticks=run(30,k); trans=np.sum(R[x2+1:]**2)/tot
    lead=x2+ticks-(x1-20)                                        # where the straight-through piece's front sits at the end ... locate pieces by windows of 2d
    front=np.max(np.nonzero(np.abs(R)>1e-12)[0]); pieces=[np.sum(R[front-2*d*m-2*d+1:front-2*d*m+1]**2)/tot for m in range(4)]
    out[name]=(trans,pieces)
pred_pieces=[t**4*r**(4*m) for m in range(4)]
ok("1. short pulse: count that comes out = %.4f (in step), %.4f (out of step); t^4/(1 - r^4) = %.4f; the first four pieces: %s against t^4 r^(4m) = %s"
   %(out["in step"][0],out["out of step"][0],t**4/(1-r**4),np.round(out["in step"][1],4),np.round(pred_pieces,4)),
   abs(out["in step"][0]-t**4/(1-r**4))<2e-3 and abs(out["out of step"][0]-t**4/(1-r**4))<2e-3 and np.allclose(out["in step"][1],pred_pieces,atol=2e-3))
# 2. long pulse
res={}
for name,k in (("in step",k_res),("out of step",k_off)):
    R,L,x1,x2,tot,spec,ticks=run(3000,k); res[name]=(np.sum(R[x2+1:]**2)/tot,predicted(spec),airy(k),np.sum(L[:x1]**2)/tot)
ok("2. long pulse: count that comes out = %.4f in step (square of the sum: %.4f, Airy at that wavelength %.4f) and %.4f out of step (%.4f, %.4f); the rest comes back (%.4f, %.4f)"
   %(res["in step"][0],res["in step"][1],res["in step"][2],res["out of step"][0],res["out of step"][1],res["out of step"][2],res["in step"][3],res["out of step"][3]),
   abs(res["in step"][0]-res["in step"][1])<2e-3 and abs(res["out of step"][0]-res["out of step"][1])<2e-3 and res["in step"][0]>0.97 and res["out of step"][0]<0.15)
ok("3. same walk, same mirrors: pieces apart -> %.3f at both wavelengths (counts add); pieces overlapping -> %.3f and %.3f (amounts add, then the square)"
   %(out["in step"][0],res["in step"][0],res["out of step"][0]), True)
m=np.arange(0,60); S_in=np.sum(t**2*(-r**2*np.exp(2j*k_res*d))**m); S_off=np.sum(t**2*(-r**2*np.exp(2j*k_off*d))**m)
ok("4. the sum over round trips, 60 terms: |sum|^2 = %.4f in step and %.4f out of step = t^4/|1 + r^2 e^{2ikd}|^2 (%.4f, %.4f); the sum of the squares of the terms is %.4f both times"
   %(abs(S_in)**2,abs(S_off)**2,airy(k_res),airy(k_off),np.sum((t**2*r**(2*m))**2)), abs(abs(S_in)**2-airy(k_res))<1e-9 and abs(abs(S_off)**2-airy(k_off))<1e-9)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
