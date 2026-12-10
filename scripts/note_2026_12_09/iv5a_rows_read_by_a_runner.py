"""IV.5a (E) 23 and (C) 7, 9, 14: checks on the rows.
 1. the reference walker in the rows solves the eight lines (uniform case) and has zero total flow
 2. each row of it has a steady flow: forward row -c x, backward row +c x, one unit of count each
 3. a runner along a random direction e, rapidity eta: the row counts are cosh(eta) + e_x sinh(eta) and
    cosh(eta) - e_x sinh(eta), at every time (no ripple); a set's count is NOT steady (ripple of (6))
 4. the flip of f_x is b_x: T8 A8_x f_0 = -A8_x T8 f_0, entry by entry (item 7)
 5. inside IV.4's four the flip and a boost along y lead from counter 1 to the same counter (item 9)
 6. two boosts, x then y, on f_0 fill f_xy with the amount S_x S_y (part (B))
 7. the product of the three direction matrices is -J on the forward row and +J on the backward row ((I) 32)
"""
import numpy as np
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float)
Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float)
Z=np.zeros((4,4))
A8=[np.block([[Ax,Z],[Z,Ax]]),np.block([[Ay,Z],[Z,Ay]]),np.block([[Az,Z],[Z,-Az]])]
T8=np.block([[Z,Az],[-Az,Z]])
a=0.7; ok=True
def Y(t):
    k,s=np.cos(a*t)/np.sqrt(2),np.sin(a*t)/np.sqrt(2)
    return np.array([k,-k,-s,-s, -s,-s,k,-k])
# 1
ts=np.linspace(0,9,37); h=1e-6
e1=max(np.abs((Y(t+h)-Y(t-h))/(2*h)-a*T8@Y(t)).max() for t in ts)
e1b=max(abs(Y(t)@A@Y(t)) for t in ts for A in A8)
print("1 solves the lines, total flow zero:",e1<1e-8 and e1b<1e-14,e1,e1b); ok&=e1<1e-8 and e1b<1e-14
# 2
Pf=np.diag([1.,1,1,1,0,0,0,0]); Pb=np.eye(8)-Pf
jf=np.array([[Y(t)@Pf@A@Pf@Y(t) for A in A8] for t in ts]); jb=np.array([[Y(t)@Pb@A@Pb@Y(t) for A in A8] for t in ts])
c2=np.abs(jf-np.array([-1,0,0])).max()<1e-14 and np.abs(jb-np.array([1,0,0])).max()<1e-14 and all(abs(Y(t)@Pf@Y(t)-1)<1e-14 for t in ts)
print("2 forward row flows along -x, backward along +x, steadily:",c2); ok&=c2
# 3
rng=np.random.default_rng(3); worst=0; ripple=0
for _ in range(20):
    e=rng.normal(size=3); e/=np.linalg.norm(e); eta=rng.uniform(.2,2)
    Ae=sum(e[k]*A8[k] for k in range(3)); B=np.cosh(eta)*np.eye(8)-np.sinh(eta)*Ae   # square of exp(-eta Ae/2)
    rf=np.array([Y(t)@Pf@B@Pf@Y(t) for t in ts]); rb=np.array([Y(t)@Pb@B@Pb@Y(t) for t in ts])
    worst=max(worst,np.abs(rf-(np.cosh(eta)+e[0]*np.sinh(eta))).max(),np.abs(rb-(np.cosh(eta)-e[0]*np.sinh(eta))).max())
    # the set u: u1=(f0+by)/r2, u2=(fx-bxy)/r2, u3=(fy+b0)/r2, u4=(fxy-bx)/r2
    def u(t):
        y=Y(t); return np.array([y[0]+y[6],y[1]-y[7],y[2]+y[4],y[3]-y[5]])/np.sqrt(2)
    A4=e[0]*Ax+e[1]*Ay+e[2]*Az; B4=np.cosh(eta)*np.eye(4)-np.sinh(eta)*A4
    ru=np.array([u(t)@B4@u(t) for t in ts]); ripple=max(ripple,ru.max()-ru.min())
print("3 row counts for a runner are steady, cosh +- e_x sinh:",worst<1e-13,worst,"; a set's count is not steady:",ripple>0.1,ripple); ok&=worst<1e-13 and ripple>0.1
# 4
f0=np.eye(8)[0]; fx=A8[0]@f0; b0=np.eye(8)[4]; bx=A8[0]@b0
c4=np.allclose(fx,np.eye(8)[1]) and np.allclose(bx,np.eye(8)[5]) and np.allclose(T8@f0,-b0) and np.allclose(T8@fx,bx) and np.allclose(T8@A8[0],-A8[0]@T8)
print("4 flip of f_0 is -b_0, flip of f_x is +b_x, flip against the boost:",c4); ok&=c4
# 5
e=np.eye(4)[0]; c5=np.allclose(T@e,-np.eye(4)[2]) and np.allclose(Ay@e,np.eye(4)[2])
print("5 in IV.4's four, flip and boost along y both lead from counter 1 to counter 3:",c5); ok&=c5
# 6
ex,ey=0.8,1.3; Cx,Sx,Cy,Sy=np.cosh(ex/2),np.sinh(ex/2),np.cosh(ey/2),np.sinh(ey/2)
r=(Cy*np.eye(8)+Sy*A8[1])@(Cx*np.eye(8)+Sx*A8[0])@f0
c6=np.allclose(r,[Cx*Cy,Sx*Cy,Cx*Sy,Sx*Sy,0,0,0,0])
print("6 two boosts on f_0: (CxCy, SxCy, CxSy, SxSy) in (f_0,f_x,f_y,f_xy):",c6); ok&=c6
# 7  the rows are the two blocks of IV.4 (F): the product of the three direction matrices is -J on the forward row, +J on the backward row
om=Ax@Ay@Az; J8=np.block([[-om,Z],[Z,-om]]); P3=A8[0]@A8[1]@A8[2]
c7=np.allclose(P3,np.block([[om,Z],[Z,-om]])) and np.allclose(P3[:4,:4],-J8[:4,:4]) and np.allclose(P3[4:,4:],J8[4:,4:]) and np.allclose(J8@J8,-np.eye(8))
print("7 A8_x A8_y A8_z = diag(omega, -omega): -J on the forward row, +J on the backward row:",c7); ok&=c7
print("ALL PASS" if ok else "FAIL")
