"""Are the two extra pairs "the z and t polarizations"? (22 Nov 2026.)  c = 1.  A potential (phi, A) with box = 0 and NO gauge condition,
plane wave e^{i(kz - wt)}, w = k:  E = -grad phi - d_t A,  B = curl A,  s = d_t phi + div A  (the quantity the Lorenz gauge sets to zero).
 1. these (s, E, B), with p = 0, obey the eight lines with a = 0:  d_t E = curl B - grad s,  d_t B = -curl E,  d_t s = -div E,  div B = 0
 2. the four polarizations of the potential:
    x, y (transverse):   light, s = 0
    z (longitudinal):    (s, E_z) with s = E_z, nothing else
    t (timelike):        (s, E_z) with the opposite sign
    z + t (along k, a pure gauge): everything zero;   z - t: twice the pair (s, E_z)
 3. the same with a second potential for the dual field gives (p, B_z)
"""
import numpy as np
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
k=1.3; w=k; dt=-1j*w; grad=np.array([0,0,1j*k])                     # d_t and grad on e^{i(kz - wt)}
def fields(phi,A):
    A=np.array(A,complex); E=-grad*phi-dt*A; B=np.cross(grad,A); s=dt*phi+grad@A; return s,E,B
def lines(s,E,B):
    return max(np.abs(dt*E-(np.cross(grad,B)-grad*s)).max(),np.abs(dt*B+np.cross(grad,E)).max(),abs(dt*s+grad@E),abs(grad@B))
pols={"x":(0,[1,0,0]),"y":(0,[0,1,0]),"z":(0,[0,0,1]),"t":(1,[0,0,0]),"z + t":(1,[0,0,1]),"z - t":(-1,[0,0,1])}
res={n:fields(*v) for n,v in pols.items()}
ok("1. for all six choices the eight lines with a = 0 and p = 0 hold (largest residual %.0e)"%max(lines(*r) for r in res.values()), max(lines(*r) for r in res.values())<1e-14)
for n,(s,E,B) in res.items():
    print("      polarization %-5s: s = %s, E = %s, B = %s"%(n,np.round(s/1j,3),np.round(E/1j,3),np.round(B/1j,3)))
s,E,B=res["z"]; st,Et,Bt=res["t"]; sg,Eg,Bg=res["z + t"]; sd,Ed,Bd=res["z - t"]
ok("2. z: only s and E_z, equal (%.0e); t: the same pair with the other sign (%.0e); z + t (along k): all zero (%.0e); z - t: twice the pair; x, y: s = 0 and E, B across"
   %(abs(s-E[2])+np.abs(E[:2]).max()+np.abs(B).max(),abs(st+s)+np.abs(Et+E).max(),abs(sg)+np.abs(Eg).max()+np.abs(Bg).max()),
   abs(s-E[2])<1e-14 and np.abs(B).max()<1e-14 and abs(st+s)<1e-14 and np.abs(Et+E).max()<1e-14 and abs(sg)+np.abs(Eg).max()+np.abs(Bg).max()<1e-14 and abs(res["x"][0])<1e-14 and abs(sd-2*s)<1e-14)
# 3. dual: a second potential (chi, C): B = -grad chi - d_t C, E = -curl C, p = d_t chi + div C
def dual(chi,C):
    C=np.array(C,complex); B=-grad*chi-dt*C; E=-np.cross(grad,C); p=dt*chi+grad@C; return p,E,B
p,E2,B2=dual(0,[0,0,1]); r=max(np.abs(dt*B2-(-np.cross(grad,E2)-grad*p)).max(),np.abs(dt*E2-np.cross(grad,B2)).max(),abs(dt*p+grad@B2),abs(grad@E2))
ok("3. the second potential's z polarization: only p and B_z, equal (%.0e), and the lines d_t B = -curl E - grad p, d_t p = -div B hold (%.0e)"%(abs(p-B2[2])+np.abs(E2).max()+np.abs(B2[:2]).max(),r), abs(p-B2[2])<1e-14 and np.abs(E2).max()<1e-14 and r<1e-14)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
