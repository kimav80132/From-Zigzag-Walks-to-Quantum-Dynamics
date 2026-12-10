"""Check the other AI's re-sorting reading (18 Nov 2026).
 1. its x-row and y-row combinations are the +1 / -1 directions of A_x and A_y (forward along x arrives from x-h)
 2. in those directions each axis move is a plain shift: (1+A)/2 = v v^T on the forward-along-that-axis combinations
 3. re-sorting one z-counter into the x-row: weights +-1/sqrt2, squares 1/2, one minus in each 2x2 block
 4. any 2x2 matrix that keeps the sum of squares with no zero entry has an odd number of minus signs (product of entries < 0)
 5. walker picture: forward-x or backward-x with 1/2, then back into the z-row with 1/2: four outcomes of 1/4 = the sampler's x-move
"""
import numpy as np
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
Gx=np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]],float); Gy=np.array([[0,1,0,0],[-1,0,0,0],[0,0,0,-1],[0,0,1,0]],float)
Z=np.zeros((4,4)); off=lambda G: np.block([[Z,G],[G.T,Z]]); Ax,Ay=off(Gx),off(Gy)
nm=['f_t','f_x','f_y','f_z','b_t','b_x','b_y','b_z']; I=nm.index
def vec(terms):
    v=np.zeros(8)
    for s,n in terms: v[I(n)]=s
    return v/np.sqrt(2)
xf=[vec([(1,'f_t'),(-1,'b_y')]),vec([(1,'f_x'),(-1,'b_z')]),vec([(1,'f_y'),(1,'b_t')]),vec([(1,'f_z'),(1,'b_x')])]
xb=[vec([(1,'f_t'),(1,'b_y')]),vec([(1,'f_x'),(1,'b_z')]),vec([(1,'f_y'),(-1,'b_t')]),vec([(1,'f_z'),(-1,'b_x')])]
yf=[vec([(1,'f_t'),(1,'b_x')]),vec([(1,'f_x'),(-1,'b_t')]),vec([(1,'f_y'),(-1,'b_z')]),vec([(1,'f_z'),(1,'b_y')])]
yb=[vec([(1,'f_t'),(-1,'b_x')]),vec([(1,'f_x'),(1,'b_t')]),vec([(1,'f_y'),(1,'b_z')]),vec([(1,'f_z'),(-1,'b_y')])]
e1=all(np.allclose(Ax@v,v) for v in xf) and all(np.allclose(Ax@v,-v) for v in xb) and all(np.allclose(Ay@v,v) for v in yf) and all(np.allclose(Ay@v,-v) for v in yb)
ok("1. table rows: x-forward = +1 of A_x, x-backward = -1, y likewise: %s"%e1, e1)
Px=sum(np.outer(v,v) for v in xf); Py=sum(np.outer(v,v) for v in yf)
ok("2. (1+A_x)/2 = sum of v v^T over the x-forward combinations: %s; same for y: %s"%(np.allclose(Px,(np.eye(8)+Ax)/2),np.allclose(Py,(np.eye(8)+Ay)/2)),
   np.allclose(Px,(np.eye(8)+Ax)/2) and np.allclose(Py,(np.eye(8)+Ay)/2))
B=np.array([[xf[0][I('f_t')],xf[0][I('b_y')]],[xb[0][I('f_t')],xb[0][I('b_y')]]])
ok("3. re-sorting (f_t, b_y) into (forward-x, backward-x): %s; squares %s; minus signs %d"%(np.round(B,3).tolist(),np.round(B**2,2).tolist(),(B<0).sum()),
   np.allclose(B**2,0.5) and (B<0).sum()==1)
rng=np.random.default_rng(0); worst=-np.inf
for _ in range(2000):
    t=rng.uniform(0,2*np.pi); R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]); R=R if rng.random()<.5 else R@np.diag([1,-1])
    if np.abs(R).min()>1e-6: worst=max(worst,np.prod(R))
ok("4. 2000 random 2x2 length-keeping matrices with no zero entry: largest product of entries %.2e (< 0: always an odd number of minus signs)"%worst, worst<0)
out=[]
for side,vs in (("+x",xf),("-x",xb)):
    v=vs[0]                                  # f_t's x-row combination of that side
    for n in ('f_t','b_y'): out.append((side,n,round((v[I('f_t')]*v[I(n)]),3)))
ok("5. walker on f_t, x-move: %s; each |weight| 1/2 out of a column sum 2 -> probability 1/4"%out, sorted(abs(o[2]) for o in out)==[0.5]*4)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
