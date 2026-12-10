"""Does III.8a's flatlander plane come out of the plane the polarization lies in? (21 Nov 2026.)  Beams along z, c = 1.
m(b) = [[cos 2b, sin 2b],[sin 2b, -cos 2b]] is III.8a's half-turn seen from the plane (a reflection across the line at angle b); R(t) a turn by t.
LIGHT (Maxwell, six numbers):
 1. with nothing depending on x, y: e_up = (E_x + B_y, E_y - B_x) obeys d_t e = -d_z e and e_dn = (E_x - B_y, E_y + B_x) obeys d_t e = +d_z e:
    two columns of two, each a vector in the plane across the motion (the polarization of the beam going up, and of the one going down)
 2. a turn of space about z by t: each column -> R(t) column.  A half-turn of space about an axis IN the plane at angle phi:
    e_up' = m(phi) e_dn, e_dn' = m(phi) e_up: the beam is reversed and its polarization reflected across the axis
 3. two half-turns, axes D apart: back to the same beam, polarization turned by 2 D  (m(p2) m(p1) = R(2(p2 - p1)))
WALKER (one set of four real counters; up column (u1,u4), down column (u2,u3)):
 4. d_t (u1,u4) = -d_z (u1,u4), d_t (u2,u3) = +d_z (u2,u3) with no flip rate and nothing depending on x, y: the same two streams
 5. a sideways direction matrix for the in-plane axis at angle phi, cos(phi) A_x + sin(phi) A_y: down column = m(phi/2) (up column), and back:
    the same reflection, at HALF the angle
 6. a turn of space about z by t: up column -> R(-+ t/2) up column: half the angle
 7. the walker's marked direction w (in the plane across the motion) is at TWICE the angle of its column: column (cos b, sin b) -> w at angle 2b + const;
    column and minus column give the same w
"""
import numpy as np
from scipy.linalg import expm
fails=[]
def ok(msg,c):
    print(("PASS  " if c else "FAIL  ")+msg)
    if not c: fails.append(msg)
rng=np.random.default_rng(17)
m=lambda b: np.array([[np.cos(2*b),np.sin(2*b)],[np.sin(2*b),-np.cos(2*b)]]); Rot=lambda t: np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
# ---- light
def maxwell_z(k):   # state (E_x,E_y,E_z,B_x,B_y,B_z), d_t E = curl B, d_t B = -curl E, on e^{ikz}
    G=np.zeros((6,6),complex); ik=1j*k
    # curl B = (-d_z B_y, d_z B_x, 0); -curl E = (d_z E_y, -d_z E_x, 0)
    G[0,4]=-ik; G[1,3]=ik; G[3,1]=ik; G[4,0]=-ik; return G
k=0.9; G=maxwell_z(k); up=np.array([[1,0,0,0,1,0],[0,1,0,-1,0,0]],complex); dn=np.array([[1,0,0,0,-1,0],[0,1,0,1,0,0]],complex)
ok("1. Maxwell along z: e_up = (E_x + B_y, E_y - B_x) has d_t e = -d_z e (%.0e); e_dn = (E_x - B_y, E_y + B_x) has d_t e = +d_z e (%.0e)"
   %(np.abs(up@G-(-1j*k)*up).max(),np.abs(dn@G-(1j*k)*dn).max()), np.abs(up@G-(-1j*k)*up).max()<1e-14 and np.abs(dn@G-(1j*k)*dn).max()<1e-14)
def cols(E,B): return np.array([E[0]+B[1],E[1]-B[0]]),np.array([E[0]-B[1],E[1]+B[0]])
E,B=rng.normal(size=3),rng.normal(size=3); E[2]=B[2]=0; eu,ed=cols(E,B)
t=0.7; R3=np.array([[np.cos(t),-np.sin(t),0],[np.sin(t),np.cos(t),0],[0,0,1]]); eu2,ed2=cols(R3@E,R3@B)
phi=0.5; n=np.array([np.cos(phi),np.sin(phi),0]); H=2*np.outer(n,n)-np.eye(3); eu3,ed3=cols(H@E,H@B)
ok("2. light: turn about z by t: columns -> R(t) columns (%.0e); half-turn about the in-plane axis at phi: e_up' = m(phi) e_dn, e_dn' = m(phi) e_up (%.0e)"
   %(max(np.abs(eu2-Rot(t)@eu).max(),np.abs(ed2-Rot(t)@ed).max()),max(np.abs(eu3-m(phi)@ed).max(),np.abs(ed3-m(phi)@eu).max())),
   max(np.abs(eu2-Rot(t)@eu).max(),np.abs(ed2-Rot(t)@ed).max())<1e-14 and max(np.abs(eu3-m(phi)@ed).max(),np.abs(ed3-m(phi)@eu).max())<1e-14)
p1,p2=0.2,0.9
ok("3. m(p2) m(p1) = R(2(p2 - p1)) (%.0e): two half-turns turn the polarization by twice the angle between their axes"%np.abs(m(p2)@m(p1)-Rot(2*(p2-p1))).max(), np.abs(m(p2)@m(p1)-Rot(2*(p2-p1))).max()<1e-14)
# ---- walker
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); Rxy=Ax@Ay
upc=lambda u: u[[0,3]]; dnc=lambda u: u[[1,2]]
ok("4. walker, a = 0, along z: A_z is +1 on (u1,u4) and -1 on (u2,u3): d_t(u1,u4) = -d_z(u1,u4), d_t(u2,u3) = +d_z(u2,u3)", np.allclose(np.diag(Az)[[0,3]],1) and np.allclose(np.diag(Az)[[1,2]],-1))
u=rng.normal(size=4); worst=0
for ph in (0.0,np.pi/2,0.5,2.1):
    An=np.cos(ph)*Ax+np.sin(ph)*Ay; v=An@u; worst=max(worst,np.abs(dnc(v)-m(ph/2)@upc(u)).max(),np.abs(upc(v)-m(ph/2)@dnc(u)).max())
ok("5. walker: cos(phi) A_x + sin(phi) A_y sends the up column to m(phi/2) x it in the down counters, and back (%.0e): A_x is m(0), A_y is m(45 deg)"%worst, worst<1e-14)
ut=expm(t*Rxy/2)@u; best=min(max(np.abs(upc(ut)-Rot(s*t/2)@upc(u)).max(),np.abs(dnc(ut)-Rot(q*t/2)@dnc(u)).max()) for s in (1,-1) for q in (1,-1))
ok("6. walker: a turn of space about z by t turns each column by t/2 (%.0e)"%best, best<1e-14)
def wdir(u_):
    w=np.array([u_@M@T@u_ for M in (Ax,Ay,Az)])/(u_@u_); return w
bs=np.linspace(0.1,2.9,8); angs=[]
for b in bs:
    ub=np.zeros(4); ub[0]=np.cos(b); ub[3]=np.sin(b); w=wdir(ub); angs.append(np.arctan2(w[1],w[0])); wz=w[2]
d=np.unwrap(np.array(angs)); slope=np.polyfit(bs,d,1)[0]; ub=np.zeros(4); ub[0]=np.cos(.4); ub[3]=np.sin(.4)
ok("7. walker beam with up column (cos b, sin b): its marked direction w lies across the motion and its angle changes %.3f times as fast as b; column and minus column give the same w (%.0e)"
   %(abs(slope),np.abs(wdir(ub)-wdir(-ub)).max()), abs(abs(slope)-2)<1e-9 and np.abs(wdir(ub)-wdir(-ub)).max()<1e-15)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
