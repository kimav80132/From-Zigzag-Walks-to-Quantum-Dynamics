"""III.8c's four counters of one dimension (u_+, u_-, v_+, v_-) inside the eight of IV.5a.
Claim: u_+ = f_0, u_- = b_0, v_+ = f_xy, v_- = b_xy (the columns 'start' and 'both' of IV.5a's table).
 1. with nothing depending on x and y, (f_0, b_0) and (f_xy, b_xy) each obey Part III's two lines, the forward counter going up z in both
 2. III.8c's walker at rest, u = (cos at, -sin at), v = T u = (-sin at, -cos at), put in those four counters with the other four empty,
    solves the eight lines and has zero flow along x, y and z at every moment: it is at rest in three dimensions
 3. it is IV.5a (2c) with the upper signs, b = R_xy f, with nothing in the columns x and y
 4. the walker's own turn J of IV.5a (17) carries u_+ onto v_+ and u_- onto v_- (and v onto -u): on these four it is III.8c's J
 5. its axis: the sorting matrices of IV.5d (2) give (0, 0, +-1): the axis is along the line z
 6. the same check for the other choice, v_+ = b_x, v_- = f_x (a pair turned round): zero flow along z, but the flow along x is not zero:
    that choice is not at rest in three dimensions
"""
import numpy as np
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); Z=np.zeros((4,4)); I8=np.eye(8)
A=[np.block([[Ax,Z],[Z,Ax]]),np.block([[Ay,Z],[Z,Ay]]),np.block([[Az,Z],[Z,-Az]])]; T8=np.block([[Z,Az],[-Az,Z]])
om=Ax@Ay@Az; J=np.block([[-om,Z],[Z,-om]]); Rxy=Ax@Ay
nm=['f0','fx','fy','fxy','b0','bx','by','bxy']; I=nm.index
ok=True
def say(n,c,m):
    global ok; ok&=bool(c); print(("PASS " if c else "FAIL ")+str(n)+" "+m)
# 1: pair lines: d_t Q+ = -d_z Q+ + a Q-, d_t Q- = +d_z Q- - a Q+
c=True
for up,dn in (('f0','b0'),('fxy','bxy')):
    c&=A[2][I(up),I(up)]==1 and A[2][I(dn),I(dn)]==-1 and T8[I(up),I(dn)]==1 and T8[I(dn),I(up)]==-1
say(1,c,"(f_0,b_0) and (f_xy,b_xy): forward counter goes up z, gains +a times its partner; backward goes down z, gains -a times its partner")
a=0.8
def state(t,second=('fxy','bxy')):
    y=np.zeros(8); y[I('f0')]=np.cos(a*t); y[I('b0')]=-np.sin(a*t); y[I(second[0])]=-np.sin(a*t); y[I(second[1])]=-np.cos(a*t); return y
ts=np.linspace(0,7,29); h=1e-6
e=max(np.abs((state(t+h)-state(t-h))/(2*h)-a*T8@state(t)).max() for t in ts); fl=max(abs(state(t)@M@state(t)) for t in ts for M in A)
say(2,e<1e-8 and fl<1e-14,"the walker at rest of III.8c in (f_0,b_0 | f_xy,b_xy) solves the eight lines (%.0e) and has zero flow along x, y, z at every moment (%.0e)"%(e,fl))
c=all(np.allclose(state(t)[4:],Rxy@state(t)[:4]) for t in ts); say(3,c,"it is b = R_xy f with nothing in the columns x and y")
e0=lambda n:I8[I(n)]
c=np.allclose(J@e0('f0'),e0('fxy')) and np.allclose(J@e0('b0'),e0('bxy')) and np.allclose(J@e0('fxy'),-e0('f0')) and np.allclose(J@e0('bxy'),-e0('b0'))
say(4,c,"J carries f_0 onto f_xy, b_0 onto b_xy, f_xy onto -f_0, b_xy onto -b_0")
rot=[A[1]@A[2],A[2]@A[0],A[0]@A[1]]; vals=np.array([[state(t)@(J@r)@state(t)/(state(t)@state(t)) for r in rot] for t in ts])
say(5,np.allclose(vals,vals[0]) and np.allclose(np.abs(vals[0]),[0,0,1]),"its axis: (Sigma_x, Sigma_y, Sigma_z) = (%+.0f, %+.0f, %+.0f) at every moment"%tuple(vals[0]))
# 6: other choice: (Q+,Q-) = (b_x, f_x)
def other(t):
    y=np.zeros(8); y[I('f0')]=np.cos(a*t); y[I('b0')]=-np.sin(a*t); y[I('bx')]=-np.sin(a*t); y[I('fx')]=-np.cos(a*t); return y
e=max(np.abs((other(t+h)-other(t-h))/(2*h)-a*T8@other(t)).max() for t in ts)
jz=max(abs(other(t)@A[2]@other(t)) for t in ts); jx=max(abs(other(t)@A[0]@other(t)) for t in ts)
say(6,e<1e-8 and jz<1e-14 and jx>0.5,"the choice (b_x, f_x) for the second pair solves the lines, has zero flow along z, but a flow along x up to %.2f c rho: not at rest in three dimensions"%(jx/2))
print("ALL PASS" if ok else "SOME FAIL")
