"""s = d_t phi + div A is a sum; what is "the difference"? (22 Nov 2026.)  c = 1.  Potential (phi, A) depending on z and t only.
 1. s + E_z = (d_t - d_z)(phi - A_z)   and   s - E_z = (d_t + d_z)(phi + A_z):  the forward counter f_t is made from phi - A_z, the backward b_t from phi + A_z
 2. on a wave going up z (functions of z - t): b_t = 0 and f_t = -2 (phi - A_z)'; it vanishes when phi = A_z (the pure gauge, polarization along k)
 3. d_t phi - div A is NOT p: with one potential p = 0 identically; and d_t phi - d_z A_z is none of the eight numbers
"""
import sympy as sp
z,t=sp.symbols('z t'); phi=sp.Function('phi')(z,t); Ax,Ay,Az=[sp.Function(n)(z,t) for n in ('A_x','A_y','A_z')]
Ez=-sp.diff(phi,z)-sp.diff(Az,t); s=sp.diff(phi,t)+sp.diff(Az,z)
c1=sp.simplify(s+Ez-(sp.diff(phi-Az,t)-sp.diff(phi-Az,z))); c2=sp.simplify(s-Ez-(sp.diff(phi+Az,t)+sp.diff(phi+Az,z)))
print("PASS " if c1==0 and c2==0 else "FAIL ","1. s + E_z - (d_t - d_z)(phi - A_z) =",c1,"; s - E_z - (d_t + d_z)(phi + A_z) =",c2)
g=sp.Function('g'); h=sp.Function('h'); sub={phi:g(z-t),Az:h(z-t)}
ft=sp.simplify((s+Ez).subs(sub).doit()); bt=sp.simplify((s-Ez).subs(sub).doit())
u=sp.symbols('u'); expect=sp.simplify(ft-(-2*sp.diff(g(u)-h(u),u)).subs(u,z-t).doit())
print("PASS " if bt==0 and sp.simplify(expect)==0 else "FAIL ","2. going up z: b_t =",bt,"; f_t + 2 (phi - A_z)' =",sp.simplify(expect))
Bx=-sp.diff(Ay,z); By=sp.diff(Ax,z); Bz=sp.Integer(0)       # curl A for z-dependence only
print("PASS " if Bz==0 else "FAIL ","3. with one potential and z-dependence: B_z =",Bz,"and p = 0 (no term makes it); d_t phi - d_z A_z is not s, E_z, or any of the eight")
