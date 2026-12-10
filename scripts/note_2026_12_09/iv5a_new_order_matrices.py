"""iv5a_new_order_matrices.py  (9 Dec 2026)  The 8x8 matrices of IV.5a (I) in the new order Y = (f_0, f_x, f_y, f_xy | b_0, b_x, b_y, b_xy),
and the sets u, v in the columns f, b.  New-form raw: X_n = (f, w), b = K w; flip G = [[0,T],[T,0]]; the i there = diag(-omega, omega)."""
import sympy as sp
Ax=sp.Matrix([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]]); Ay=sp.Matrix([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]]); Az=sp.diag(1,-1,-1,1)
T=sp.Matrix([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]]); I4=sp.eye(4); Z4=sp.zeros(4,4); om=Ax*Ay*Az; Rxy=Ax*Ay; Ryz=Ay*Az; Rzx=Az*Ax
K=sp.Matrix([[0,0,1,0],[0,0,0,-1],[1,0,0,0],[0,-1,0,0]]); blk=lambda p,q,r,s: sp.Matrix(sp.BlockMatrix([[p,q],[r,s]]))
Pm=blk(I4,Z4,Z4,K); Pi=Pm.inv(); ok=[]
def P(flag,msg): ok.append(bool(flag)); print(("PASS " if flag else "FAIL ")+msg)
conj=lambda M: Pm*M*Pi
A8=[conj(blk(k,Z4,Z4,k)) for k in (Ax,Ay,Az)]; T8=conj(blk(Z4,T,T,Z4)); J8=conj(blk(-om,Z4,Z4,om)); JT=J8*T8
P(A8[0]==blk(Ax,Z4,Z4,Ax) and A8[1]==blk(Ay,Z4,Z4,Ay) and A8[2]==blk(Az,Z4,Z4,-Az), "1 direction matrices in the order (f | b): diag(A_x, A_x), diag(A_y, A_y), diag(A_z, -A_z)")
P(T8==blk(Z4,Az,-Az,Z4), "2 the flip: [[0, A_z], [-A_z, 0]]")
P(J8==blk(-om,Z4,Z4,-om), "3 the walker's own turn J: diag(-omega, -omega): it stays inside each row")
P(JT==blk(Z4,-Rxy,Rxy,Z4) and JT*JT==sp.eye(8), "4 J times the flip: [[0, -R_xy], [R_xy, 0]], square +1")
P(all(J8*k==k*J8 for k in A8) and J8*T8==T8*J8 and J8*J8==-sp.eye(8) and T8*T8==-sp.eye(8) and all(T8*k==-k*T8 for k in A8), "5 J commutes with the three direction matrices and with the flip; J^2 = -1; the flip goes against the three, flip^2 = -1")
f=sp.Matrix(sp.symbols('f_0 f_x f_y f_xy',real=True)); b=sp.Matrix(sp.symbols('b_0 b_x b_y b_xy',real=True))
print("     -omega f =",list(-om*f),"   R_xy f =",list(Rxy*f))
P(list(Rxy*f)==[f[3],f[2],-f[1],-f[0]] and list(-om*f)==[-f[3],f[2],-f[1],f[0]], "6 R_xy f = (f_xy, f_y, -f_x, -f_0);  J on a row: (f_0, f_x, f_y, f_xy) -> (-f_xy, f_y, -f_x, f_0)")
# rest: J T Y = Y  <=>  b = R_xy f
Y=sp.Matrix.vstack(f,b); eq=(JT*Y-Y)
sol=sp.solve(list(eq),list(b),dict=True)[0]
P([sol[b[i]] for i in range(4)]==list(Rxy*f), "7 rest: (J flip) Y = Y  is  b = R_xy f:  b_0 = f_xy, b_x = f_y, b_y = -f_x, b_xy = -f_0;  (J flip) Y = -Y is b = -R_xy f")
# the sets u, v in the columns:  u = (f + K^-1 b)/r2,  v = omega (f - K^-1 b)/r2
r2=1/sp.sqrt(2); w=K.inv()*b; u=r2*(f+w); v=r2*om*(f-w)
want_u=[r2*(f[0]+b[2]),r2*(f[1]-b[3]),r2*(f[2]+b[0]),r2*(f[3]-b[1])]; want_v=[r2*(f[3]+b[1]),r2*(b[0]-f[2]),r2*(f[1]+b[3]),r2*(b[2]-f[0])]
P(all(sp.simplify(u[i]-want_u[i])==0 and sp.simplify(v[i]-want_v[i])==0 for i in range(4)), "8 the sets: u = (f_0 + b_y, f_x - b_xy, f_y + b_0, f_xy - b_x)/r2,  v = (f_xy + b_x, b_0 - f_y, f_x + b_xy, b_y - f_0)/r2")
# on the sets the lines are the document's (14): flip T inside each, J = [[0,-1],[1,0]]
Xm=blk(r2*I4,r2*I4,r2*om,-r2*om)*Pi          # (u, v) = Xm Y
P((Xm*T8*Xm.inv()-blk(T,Z4,Z4,T)).applyfunc(sp.simplify)==sp.zeros(8,8) and (Xm*J8*Xm.inv()-blk(Z4,-I4,I4,Z4)).applyfunc(sp.simplify)==sp.zeros(8,8)
  and all((Xm*A8[i]*Xm.inv()-blk(k,Z4,Z4,k)).applyfunc(sp.simplify)==sp.zeros(8,8) for i,k in enumerate((Ax,Ay,Az))),
  "9 on the sets (u, v): the flip is T inside each set, the direction matrices are A_k on each set, and J carries u onto v: the lines (14) and J of (15) as they stand")
# turns of the starting counter (for (G)):  R_yz f_0 -> f_y,  R_zx f_0 -> -f_x,  R_xy f_0 -> -f_xy ; same on the backward row in its order
e=lambda i: sp.Matrix([1 if j==i else 0 for j in range(4)])
Rb=[K*R*K.inv() for R in (Ryz,Rzx,Rxy)]
P(Ryz*e(0)==e(2) and Rzx*e(0)==-e(1) and Rxy*e(0)==-e(3) and Rb[0]*e(0)==-e(2) and Rb[1]*e(0)==e(1) and Rb[2]*e(0)==-e(3),
  "10 turns: on the forward row R_yz f_0 = f_y, R_zx f_0 = -f_x, R_xy f_0 = -f_xy; on the backward row (its own order) the turn in (y,z) gives -b_y, in (z,x) gives +b_x, in (x,y) gives -b_xy")
print("ALL PASS" if all(ok) else "SOME FAIL")
