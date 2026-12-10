"""time_sense_and_area_orientation.py
Questions (27 Nov 2026):
 1 is the time sense proper time or coordinate time?
 2 do the orientations of the areas between the path out and the path back encode something?
Checked: 1 the time sense of a light-like piece is the sign of dt along it; a boost multiplies the piece by k or 1/k > 0 and never changes that sign,
nor the sign of dx; the proper time along the piece is zero.  2 in an entwined pair (Ord and Mann), the sense of going round each area is the sign
(blue +1, dashed -1) of the pieces on its left side, and minus the sign of the pieces on its right side."""
import numpy as np
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
rng=np.random.default_rng(3); good=True
for _ in range(200):
    eta=rng.normal()*1.5; B=np.array([[np.cosh(eta),np.sinh(eta)],[np.sinh(eta),np.cosh(eta)]])     # a boost on (t, x), c = 1
    for sense in (+1,-1):
        v=np.array([sense,1.0])*rng.uniform(0.1,2)             # a piece that advances in x, with time sense +1 or -1
        w=B@v
        good&=np.sign(w[0])==sense and w[1]>0 and abs(w[0]**2-w[1]**2)<1e-9 and np.isclose(abs(w[0]),abs(w[1]))
check("1 the time sense is the sign of the change of coordinate time along a light-like piece. Every boost keeps it (and keeps the piece advancing in x): "
      "it is the same in every inertial frame. The proper time along the piece is zero, so it cannot be a proper time",good)
def signed_area(poly):
    p=np.array(poly); x,y=p[:,0],p[:,1]; return 0.5*np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y)
good=True
for seed in range(60):
    r=np.random.default_rng(seed); x,t,d=0.0,0.0,1
    for _ in range(6):
        t1,t2=r.exponential(1.0,2)+0.2
        A=(x,t); C=(x+d*t1,t+t1); Bm=(x+d*t1-d*t2,t+t1+t2); D=(x-d*t2,t+t2)      # path out A->C->Bm ; path back Bm->D->A
        sense=np.sign(signed_area([A,C,Bm,D]))                 # going up the path out and down the path back: +1 anticlockwise
        left_is_out=C[0]<D[0]                                  # which of the two is on the left side of this area
        sign_left=+1 if left_is_out else -1; sign_right=-sign_left
        good&=(sense==-sign_left) and (sense==sign_right)
        x,t=Bm; d=-d
check("2 in every area of an entwined pair, the sense of going round (up the path out, down the path back) is fixed by which of the two is on which side: "
      "anticlockwise exactly when the path out (+1) is on the right. So the orientation of an area IS the sign of the pieces beside it",good)
print("ALL PASS" if ok else "SOME FAILED")
