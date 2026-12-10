"""Euler-Maclaurin applied to the turn angles of the tick table U of the gap (idea of 28 Nov 2026): tick kept, no flips.  hbar = c = 1.
 1. back to the same amount after t ticks: (U^t)_AA = (-1)^m at t = 2mL, 0 otherwise; with a tag u per tick the sum over t is 1/(1 + u^{2L})
 2. w(th) = pi B_2(th/2 pi) = (1/pi) sum_{t>=1} cos(t th)/t^2 on 0 <= th <= 2 pi
 3. the turn angles are the 2L midpoints th_j = (j - 1/2) h, h = pi/L, of the circle; midpoint Euler-Maclaurin, exact for a quadratic:
    sum_j w(th_j) = (1/h) int_0^{2pi} w - (h/24)[w'(2pi) - w'(0)] = 0 - pi/(24 L)
 4. the nodes moved by x (walls that turn the pair by 2 pi x): sum_j w((j + x) h) = (pi/2L) B_2(x + 1): the Bernoulli polynomial is the energy
    as a function of the walls' turn
"""
import numpy as np, sympy as sp
fails = []
def ok(msg, cond):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond: fails.append(msg)
def gap(Lg):
    U = np.zeros((2*Lg, 2*Lg))
    for z in range(Lg):
        if z+1 < Lg: U[z+1, z] = 1
        else: U[Lg+z, z] = -1
        if z-1 >= 0: U[Lg+z-1, Lg+z] = 1
        else: U[z, Lg+z] = 1
    return U
L = 5; U = gap(L); good = True; u = 0.8; tot = np.zeros(2*L); P = np.eye(2*L)
for t in range(1, 8*L+1):
    P = U@P; dg = np.diag(P)
    good &= np.allclose(dg, (-1)**(t//(2*L)) if t % (2*L) == 0 else 0)
res = np.diag(np.linalg.inv(np.eye(2*L) - u*U))
ok("1. L = 5: (U^t)_AA = (-1)^m at t = 2mL and 0 otherwise, t up to 8L; sum_t u^t (U^t)_AA = 1/(1 + u^{2L}) at u = 0.8 (%.1e)" % np.abs(res - 1/(1+u**(2*L))).max(),
   good and np.allclose(res, 1/(1+u**(2*L))))
th = np.array([0.3, 1.7, 3.1, 5.9]); w = lambda t: np.pi*((t/(2*np.pi))**2 - t/(2*np.pi) + 1/6)
ser = np.array([sum(np.cos(t*x)/t**2 for t in range(1, 400001))/np.pi for x in th])
ok("2. w(th) = pi B_2(th/2 pi) = (1/pi) sum cos(t th)/t^2 at th = 0.3, 1.7, 3.1, 5.9 (%.1e)" % np.abs(ser - w(th)).max(), np.abs(ser - w(th)).max() < 1e-5)
t, h, x, Ls = sp.symbols('t h x L', positive=True)
ws = sp.pi*((t/(2*sp.pi))**2 - t/(2*sp.pi) + sp.Rational(1, 6))
integ = sp.integrate(ws, (t, 0, 2*sp.pi)); jump = sp.diff(ws, t).subs(t, 2*sp.pi) - sp.diff(ws, t).subs(t, 0)
good3 = True
for LL in (3, 7, 20):
    s = sum(ws.subs(t, (sp.Rational(2*j-1, 2))*sp.pi/LL) for j in range(1, 2*LL+1))
    good3 &= sp.simplify(s + sp.pi/(24*LL)) == 0
ok("3. int_0^{2pi} w = %s; w'(2pi) - w'(0) = %s; the sum over the 2L midpoints is -(h/24) x 1 = -pi/24L exactly (L = 3, 7, 20)" % (integ, jump), integ == 0 and jump == 1 and good3)
good4 = True
for LL in (3, 8):
    for xx in (sp.Rational(-1, 2), sp.Rational(-1, 4), 0, sp.Rational(-9, 10)):
        s = sum(ws.subs(t, (j+xx)*sp.pi/LL) for j in range(1, 2*LL+1))
        good4 &= sp.simplify(s - (sp.pi/(2*LL))*((xx+1)**2 - (xx+1) + sp.Rational(1, 6))) == 0
ok("4. nodes (j + x) h: the sum is (pi/2L) B_2(x + 1), exactly, at x = -1/2, -1/4, 0, -9/10 and L = 3, 8", good4)
print("\n%s" % ("ALL PASS" if not fails else "FAILED: %d" % len(fails)))
