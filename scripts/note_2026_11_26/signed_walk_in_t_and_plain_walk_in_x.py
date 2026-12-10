"""signed_walk_in_t_and_plain_walk_in_x.py
Idea (27 Nov 2026): Ord and Mann's walk has t as its clock and stays inside the light cone; ours has x as its clock and lives outside
it; could "one side of the cone seen from the other" be the link between the two pictures?   Master III.14, III.15 (1)-(8).
Three walks from one point, each with its loss taken out, c = 1, sigma = (a^2/4)(x^2 - t^2), g0(sigma) = sum sigma^n/(n!)^2:
  OURS      clock x, the time sense flips, every path +1            -> outside the cone, sigma > 0
  ORD-MANN  clock t, the direction flips, sign -1 every second corner -> inside the cone, sigma < 0
  PLAIN     clock t, the direction flips, every path +1 (the telegraph process) -> inside the cone"""
import numpy as np
from math import factorial
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
a,h,n=1.3,0.004,500                                  # flip rate, lattice step, number of steps: the clock reaches n h = 2
g0=lambda s: sum(s**k/factorial(k)**2 for k in range(40))
S=np.array([[0,1],[1,0]],float); T=np.array([[0,1],[-1,0]],float)
def walk(mark):                                       # start in the + counter at the origin; one tick = one step, then 1 + a h (mark matrix)
    size=2*n+1; d=np.zeros((2,size)); d[0,n]=1.0
    for _ in range(n):
        d=np.array([np.roll(d[0],1),np.roll(d[1],-1)]); d=d+a*h*(mark@d)
    return d[1]/(2*h)                                 # the - counter, as a density in the coordinate that is not the clock
ours=walk(S); ord_=walk(T); plain=walk(S)             # OURS and PLAIN are the same lattice rule; what differs is which coordinate the clock is
L=n*h; off=np.arange(-n,n+1)*h; pick=[i for i in range(len(off)) if abs(off[i])<0.9*L and (i-n)%2==0][::25]
sig_out=lambda t,x: (a*a/4)*(x*x-t*t)
e1=max(abs(ours[i]-(+a/2)*g0(sig_out(off[i],L))) for i in pick)        # ours: clock x = L, the other coordinate is t = off
e2=max(abs(ord_[i]-(-a/2)*g0(sig_out(L,off[i]))) for i in pick)        # Ord-Mann: clock t = L, the other coordinate is x = off
e3=max(abs(plain[i]-(+a/2)*g0(-sig_out(L,off[i]))) for i in pick)      # plain telegraph in t: the other sign of a^2
check("1 OURS, outside the cone: the backward counter is +(a/2) g0(sigma), sigma > 0 (max error %.1e)"%e1,e1<2e-2)
check("2 ORD AND MANN's signed walk, inside the cone: the left-going counter is -(a/2) g0(sigma) with the SAME g0 and the SAME sigma = (a^2/4)(x^2 - t^2), now < 0 (max error %.1e)"%e2,e2<2e-2)
check("3 the PLAIN telegraph process in t, inside the cone, is NOT that function: it is +(a/2) g0(-sigma) (max error %.1e); against -(a/2) g0(sigma) it is off by %.2f"
      %(e3,max(abs(plain[i]+(a/2)*g0(sig_out(L,off[i]))) for i in pick)),e3<2e-2 and max(abs(plain[i]+(a/2)*g0(sig_out(L,off[i]))) for i in pick)>0.5)
check("4 so: exchanging x and t takes our walk to the plain telegraph process (same rule, 1 and 3), not to Ord and Mann's; their sign rule is what brings "
      "it back onto our function: in sigma = (a^2/4)(x^2 - t^2) the sign can be changed by changing the side of the cone or by changing a^2 to -a^2, "
      "and their rule does the second (two corners = -1)",
      np.allclose(ours,plain) and np.allclose(T@T,-np.eye(2)) and np.allclose(S@S,np.eye(2)))
print("ALL PASS" if ok else "SOME FAILED")
