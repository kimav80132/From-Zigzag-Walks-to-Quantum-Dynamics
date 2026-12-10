"""The tick-kept expressions of draft 2 taken to the continuous limit in the four steps of the Fourier derivation (29 Nov 2026).
Letters of that derivation: eps = the tick, N = 2L places, P = N eps = the round trip (held fixed), Delta = 2 pi/P = the spacing of the patterns,
eps Delta N = 2 pi.  Patterns W_j = (j - 1/2) Delta, j = -L+1 .. L.  hbar = c = 1, so P = 2d.
 1. exact, finite: (U^n)_AA = (1/N) sum_j e^{i W_j n eps} = (-1)^m at n = mN, 0 at other whole n
 2. the same sum at any time tau (geometric series of shifts): (1/N) sin(pi tau/eps)/sin(pi tau/P)
 3. = kernel + images one period apart, with alternating sign: sum_l (-1)^l (eps/pi) sin(pi (tau - l P)/eps)/(tau - l P)
 4. limit eps -> 0, P fixed: each piece is eps x a spike of area 1 at tau = l P: int of (1/eps) x piece over a window round l P -> (-1)^l
 5. energy by returns: (1/eps)(1/pi) sum_n Tr U^n/n^2 = (1/(pi P)) sum_l (-1)^l/l^2 = -pi/(12 P), the same at every eps
 6. energy by patterns: three sums, each ~ P/eps^2: pi P/(6 eps^2), -pi P/(4 eps^2), pi P/(12 eps^2) - pi/(12 P); their sum is -pi/(12 P)
 7. patterns as integral + images (Poisson with the half step): the integral (l = 0) is 0 with the tick's weight; the image l is (-1)^l/(2 pi P l^2);
    with the weight -|W|/2 alone the images are the same and the integral is the part that diverges
"""
import numpy as np, mpmath as mp
mp.mp.dps = 25
fails = []
def ok(m, c):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: fails.append(m)
P = 2.6
def setup(L):
    N = 2*L; eps = P/N; Delta = 2*np.pi/P; W = (np.arange(-L+1, L+1)-0.5)*Delta
    return N, eps, Delta, W
L = 8; N, eps, Delta, W = setup(L)
vals = [np.sum(np.exp(1j*W*n*eps)).real/N for n in range(0, 3*N+1)]
ok("1. (1/N) sum_j e^{i W_j n eps}: %s at n = 0, N, 2N, 3N and 0 at the other whole n (largest %.0e)" % ([round(vals[k*N]) for k in range(4)],
   max(abs(v) for i, v in enumerate(vals) if i % N)), [round(vals[k*N]) for k in range(4)] == [1, -1, 1, -1] and max(abs(v) for i, v in enumerate(vals) if i % N) < 1e-12)
taus = np.array([0.137, 0.9, 1.31, 2.45, 3.02])
lhs = np.array([np.sum(np.exp(1j*W*t)).real/N for t in taus]); geo = np.sin(np.pi*taus/eps)/np.sin(np.pi*taus/P)/N
def images(t, eps, lmax=200000):
    l = np.arange(-lmax, lmax+1)
    return np.sum((-1.0)**np.abs(l)*(eps/np.pi)*np.sin(np.pi*(t-l*P)/eps)/(t-l*P))
img = np.array([images(t, eps) for t in taus])
ok("2-3. at tau = 0.137, 0.9, 1.31, 2.45, 3.02: the sum = sin(pi tau/eps)/(N sin(pi tau/P)) (%.0e) = kernel + alternating images (%.0e)"
   % (np.abs(lhs-geo).max(), np.abs(lhs-img).max()), np.abs(lhs-geo).max() < 1e-12 and np.abs(lhs-img).max() < 1e-5)
rows = []; good4 = True
for LL in (8, 64, 512):
    Nn, ee, Dd, Ww = setup(LL)
    for l in (0, 1, 2):
        area = float(mp.quad(lambda t: mp.sin(mp.pi*(t)/ee)/(mp.pi*t) if t != 0 else 1/ee, mp.linspace(-0.6, 0.6, 2*int(1.2/ee)+1)))
        good4 &= abs(area - 1) < 0.2*ee/0.1625 + 0.05
    rows.append("eps=%.4f: area %.4f" % (ee, area))
ok("4. the piece at tau = l P, divided by eps, has area -> 1 over a window of half-width 0.6 round it, times (-1)^l [%s]" % "; ".join(rows), good4)
B2 = lambda y: y*y - y + 1/6.0
rows = []; good5 = True
for LL in (3, 12, 200):
    Nn, ee, Dd, Ww = setup(LL)
    Eret = sum(Nn*(-1)**m/(m*Nn)**2 for m in range(1, 200001))/(np.pi*ee)
    th = np.mod(Ww*ee, 2*np.pi); Epat = np.pi*np.sum(B2(th/(2*np.pi)))/ee
    t1 = np.pi*P/(6*ee**2); t2 = -np.sum(np.abs(Ww))/2; t3 = np.sum(Ww**2)*ee/(4*np.pi)
    good5 &= abs(Eret + np.pi/(12*P)) < 1e-7 and abs(Epat + np.pi/(12*P)) < 1e-6*max(1, t1) and abs(t1+t2+t3 + np.pi/(12*P)) < 1e-6*max(1, t1)
    good5 &= abs(t2 + np.pi*P/(4*ee**2)) < 1e-6*t1 and abs(t3 - (np.pi*P/(12*ee**2) - np.pi/(12*P))) < 1e-6*t1
    rows.append("eps=%.4f: returns %.8f; three terms %.3f, %.3f, %.3f, sum %.8f" % (ee, Eret, t1, t2, t3, t1+t2+t3))
ok("5-6. energy at three ticks, -pi/(12 P) = %.8f [%s]" % (-np.pi/(12*P), " | ".join(rows)), good5)
LL = 12; Nn, ee, Dd, Ww = setup(LL)
w = lambda th: np.pi/6 - abs(th)/2 + th*th/(4*np.pi)
ints = float(mp.quad(lambda th: w(th), [-mp.pi, 0, mp.pi]))
imgs = []
for l in (1, 2, 3):
    Fh = float(mp.quad(lambda th: w(th)*mp.cos(th*l*Nn), mp.linspace(-mp.pi, mp.pi, 2*l*Nn+1)))/ee**2      # int F(W) e^{i W l P} dW, F = w(W eps)/eps
    imgs.append(((-1)**l)*Fh/Dd)
tgt = [((-1)**l)/(2*np.pi*P*l*l) for l in (1, 2, 3)]
tot = 2*sum(((-1)**l)/(2*np.pi*P*l*l) for l in range(1, 400001))
ok("7. integral of the tick's weight over the angles: %.1e; images l = 1, 2, 3: %.8f, %.8f, %.8f against (-1)^l/(2 pi P l^2) = %.8f, %.8f, %.8f; all images, both signs of l: %.8f"
   % (ints, imgs[0], imgs[1], imgs[2], tgt[0], tgt[1], tgt[2], tot), abs(ints) < 1e-12 and max(abs(a-b) for a, b in zip(imgs, tgt)) < 1e-9 and abs(tot + np.pi/(12*P)) < 1e-6)
print("\n%s" % ("ALL PASS" if not fails else "FAILED: %d" % len(fails)))
