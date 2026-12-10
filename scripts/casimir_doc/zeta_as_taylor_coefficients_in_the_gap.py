"""Zeta at negative whole numbers as the Taylor coefficients, in the gap L, of the sum up to L (question of 29 Nov 2026).  y = 2 s L.
 1. light: growth of the count per step, less the settled s:  d/dL ln(1 - e^{-2sL}) = 2s/(e^{2sL} - 1)
        = (1/L)[1 - sL - sum_{m>=1} zeta(-m) (2sL)^{m+1}/m!]          (the document's operator D/Delta, with D = 2sL and Delta = e^{2sL} - 1)
 2. the sum up to L itself, light:  ln(1 - e^{-y}) = ln y - y/2 - sum_{m>=1} zeta(-m) y^{m+1}/((m+1) m!)
 3. walker:  1/(e^y + 1) = sum_{n>=0} eta(-n) (-y)^n/n!,  eta(-n) = (1 - 2^{n+1}) zeta(-n)
 4. the same quantity as round trips: 1/(e^y - 1) = sum_{m>=1} e^{-m y}; the two expansions are of one function
 5. the series in L converges only for |y| < 2 pi (light), pi (walker): it cannot be integrated over s term by term
"""
import mpmath as mp
mp.mp.dps = 30
fails = []
def ok(m, c):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: fails.append(m)
s, L = mp.mpf('0.7'), mp.mpf('1.3'); y = 2*s*L
ser1 = (1 - s*L - mp.nsum(lambda m: mp.zeta(-m)*y**(m+1)/mp.factorial(m), [1, 60]))/L
ok("1. 2s/(e^{2sL} - 1) = %.15f = (1/L)[1 - sL - sum zeta(-m)(2sL)^{m+1}/m!] = %.15f; the term in L is -4 zeta(-1) s^2 L = s^2 L/3" % (2*s/(mp.exp(y)-1), ser1),
   abs(2*s/(mp.exp(y)-1) - ser1) < 1e-20 and abs(-4*mp.zeta(-1) - mp.mpf(1)/3) < 1e-25)
ser2 = mp.log(y) - y/2 - mp.nsum(lambda m: mp.zeta(-m)*y**(m+1)/((m+1)*mp.factorial(m)), [1, 60])
ok("2. ln(1 - e^{-y}) = %.15f = ln y - y/2 - sum zeta(-m) y^{m+1}/((m+1) m!) = %.15f" % (mp.log(1-mp.exp(-y)), ser2), abs(mp.log(1-mp.exp(-y)) - ser2) < 1e-20)
eta = lambda n: (1 - 2**(n+1))*mp.zeta(-n)
ser3 = mp.nsum(lambda n: eta(n)*(-y)**n/mp.factorial(n), [0, 80])
ok("3. 1/(e^y + 1) = %.15f = sum eta(-n)(-y)^n/n! = %.15f; eta(0) = %s, eta(-1) = %s" % (1/(mp.exp(y)+1), ser3, mp.nstr(eta(0), 4), mp.nstr(eta(1), 4)),
   abs(1/(mp.exp(y)+1) - ser3) < 1e-18)
rt = mp.nsum(lambda m: mp.exp(-m*y), [1, mp.inf])
ok("4. 1/(e^y - 1) = sum over round trips e^{-m y}: %.15f, %.15f" % (1/(mp.exp(y)-1), rt), abs(1/(mp.exp(y)-1) - rt) < 1e-25)
yb = mp.mpf(7)
part = [float(1 - yb/2 - mp.nsum(lambda m: mp.zeta(-m)*yb**(m+1)/mp.factorial(m), [1, M])) for M in (20, 40, 60)]
ok("5. at y = 7 > 2 pi the series in L does not settle: partial sums %.3g, %.3g, %.3g against y/(e^y - 1) = %.6f" % (part[0], part[1], part[2], yb/(mp.exp(yb)-1)),
   abs(part[2]) > 10*abs(part[0]) or abs(part[2] - float(yb/(mp.exp(yb)-1))) > 1)
print("\n%s" % ("ALL PASS" if not fails else "FAILED: %d" % len(fails)))
