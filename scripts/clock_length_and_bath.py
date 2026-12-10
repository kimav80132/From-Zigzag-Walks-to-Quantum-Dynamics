"""VI.8 (F): when the clock length is a temperature. A plate of walkers whose columns are filled as at temperature T has, at every rate Omega,
   (weight of its lines going down) / (weight of its lines going up) = exp(-Omega/T)          (units hbar = k_B = 1).
A slot of energy E that exchanges energy with the plate one line at a time then settles on f = 1/(exp(E/T)+1): VI.8 (2) with the clock
length tau = 1/T.  What is PUT IN: the plate's fillings (its temperature) and the rule "one line at a time, at rates proportional to the
plate's line weights".  What is checked: that contact passes the plate's ratio on, whatever the strengths of the contacts are.
  1. the plate, on III.15a's tick: down/up = exp(-Omega/T) and (up+down)/(up-down) = coth(Omega/2T), line by line
  2. one slot, E = +w and E = -w: the rate equation run from empty and from full ends on the Fermi function
  3. three pairs of slots (64 fillings), contacts of random strengths: the stationary shares are VI.8 (1)'s weights with tau = 1/T,
     and their entropy is VI.8 (4)
  4. heat: when the plate's temperature is changed a little, the energy that crosses from the plate equals the change of <E>, and
     T dS_count = that energy
  5. two plates at different temperatures on one slot: energy flows from the hot one to the cold one; none at equal temperatures
  6. (for the vertex notes) the settled configuration's sign at a finite clock: f(-w) - f(+w) = tanh(w tau/2) -> 1
"""
import numpy as np, itertools
fails = []
def ok(msg, cond):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond: fails.append(msg)

def tick(L, th):
    U = np.zeros((2*L, 2*L)); c, s = np.cos(th), np.sin(th)
    for y in range(L):
        U[2*y,     2*((y - 1) % L)] += c;  U[2*y,     2*((y + 1) % L) + 1] += s
        U[2*y + 1, 2*((y - 1) % L)] += -s; U[2*y + 1, 2*((y + 1) % L) + 1] += c
    return U
fermi = lambda E, T: 1.0/(np.exp(E/T) + 1.0)
h = lambda p: 0.0 if p <= 0 or p >= 1 else -p*np.log(p) - (1 - p)*np.log(1 - p)

# ---------- 1. the plate ----------
L, th, T = 9, 0.41, 0.37
U = tick(L, th)
lam, V = np.linalg.eig(U)
eps = -np.angle(lam)                                  # quasi-energies, U v = exp(-i eps) v
V = V/np.linalg.norm(V, axis=0)
n = fermi(eps, T)
site = slice(0, 2)                                    # the two counters of site 0
N = V[site, :].conj().T @ V[site, :]                  # N[e, o] = overlap of columns e and o on that site
W = (np.abs(N)**2) * np.outer(1 - n, n)               # W[e, o] = n_o (1 - n_e) |N_eo|^2 : line o -> e
worst, worst2, cnt = 0.0, 0.0, 0
for o in range(2*L):
    for e in range(2*L):
        Om = eps[e] - eps[o]
        if Om > 1e-9 and W[e, o] > 1e-14:
            up, down = W[e, o], W[o, e]
            worst = max(worst, abs(down/up/np.exp(-Om/T) - 1))
            worst2 = max(worst2, abs((up + down)/(up - down)*np.tanh(Om/(2*T)) - 1)); cnt += 1
ok("1. plate = III.15a's tick on %d sites, columns filled as at T = %.2f: on %d lines down/up = exp(-Omega/T) to %.1e and "
   "(up+down)/(up-down) = coth(Omega/2T) to %.1e" % (L, T, cnt, worst, worst2), worst < 1e-10 and worst2 < 1e-9 and cnt > 50)

# ---------- 2. one slot ----------
def relax(E, T, f0, g=0.7, dt=1e-3, steps=60000):
    r = np.exp(-E/T); fill, empty = g*r/(1 + r), g/(1 + r)        # any pair of rates with fill/empty = exp(-E/T)
    f = f0
    for _ in range(steps): f += dt*((1 - f)*fill - f*empty)
    return f
w = 1.3; res = []
for E in (+w, -w):
    a, b = relax(E, T, 0.0), relax(E, T, 1.0)
    res.append(max(abs(a - fermi(E, T)), abs(b - fermi(E, T))))
ok("2. one slot in contact, E = +%.1f and -%.1f: from empty and from full it ends on 1/(exp(E/T)+1) = %.6f, %.6f (worst %.1e)"
   % (w, w, fermi(w, T), fermi(-w, T), max(res)), max(res) < 1e-9)

# ---------- 3. three pairs of slots, 64 fillings ----------
rng = np.random.default_rng(5)
ws = np.array([0.6, 1.1, 1.7]); E = np.concatenate([ws, -ws]); tau = 1.0/T
states = list(itertools.product((0, 1), repeat=6)); idx = {s: i for i, s in enumerate(states)}
g = rng.uniform(0.2, 3.0, 6)                                   # strengths of the six contacts: arbitrary
R = np.zeros((64, 64))
for s in states:
    for k in range(6):
        t = list(s); t[k] = 1 - s[k]; t = tuple(t)
        r = np.exp(-E[k]/T)
        rate = g[k]*r/(1 + r) if s[k] == 0 else g[k]/(1 + r)    # fill : empty = exp(-E/T), the plate's ratio
        R[idx[t], idx[s]] += rate; R[idx[s], idx[s]] -= rate
ev, vec = np.linalg.eig(R); p = np.real(vec[:, np.argmin(np.abs(ev))]); p = p/p.sum()
wgt = np.array([np.exp(-tau*np.dot(E, s)) for s in states]); Z = wgt.sum()
Zprod = np.prod([(1 + np.exp(x*tau))*(1 + np.exp(-x*tau)) for x in ws])
S_stat = -np.sum(p*np.log(p)); Emean = np.dot(p, [np.dot(E, s) for s in states])
S4 = np.log(Z) + tau*Emean; Sh = sum(h(fermi(x, T)) for x in E)
ok("3. 64 fillings, six contacts of random strengths: stationary shares = VI.8 (1)'s weights at tau = 1/T to %.1e; Z = product form "
   "to %.1e; entropy %.6f = ln Z + tau<E> = sum h(f) to %.1e"
   % (np.abs(p - wgt/Z).max(), abs(Z/Zprod - 1), S_stat, max(abs(S_stat - S4), abs(S_stat - Sh))),
   np.abs(p - wgt/Z).max() < 1e-12 and abs(Z/Zprod - 1) < 1e-12 and max(abs(S_stat - S4), abs(S_stat - Sh)) < 1e-10)

# ---------- 4. heat ----------
def stat(Tx):
    f = fermi(E, Tx); return f, float(np.dot(E, f)), sum(h(x) for x in f)
ratios = []
for dT in (0.02, 0.005, 0.00125):
    f0, E0, S0 = stat(T); f1, E1, S1 = stat(T + dT)
    f = f0.copy(); Q = 0.0; dt = 2e-3                            # relax to the plate at T + dT; Q = energy that crossed from the plate
    for _ in range(40000):
        r = np.exp(-E/(T + dT)); net = g*((1 - f)*r/(1 + r) - f/(1 + r))
        Q += dt*np.dot(E, net); f += dt*net
    ratios.append((abs(Q/(E1 - E0) - 1), (T + dT/2)*(S1 - S0)/Q))
ok("4. plate warmed by dT = 0.02, 0.005, 0.00125: energy crossed from the plate = change of <E> to %.1e; "
   "T dS_count / that energy = %.6f, %.6f, %.6f" % (max(r[0] for r in ratios), ratios[0][1], ratios[1][1], ratios[2][1]),
   max(r[0] for r in ratios) < 1e-6 and abs(ratios[2][1] - 1) < 1e-6 and abs(ratios[0][1] - 1) < 1e-3)

# ---------- 5. two plates ----------
def two(E1, Th, Tc, gh=0.9, gc=0.4):
    rh, rc = np.exp(-E1/Th), np.exp(-E1/Tc)
    fill = gh*rh/(1 + rh) + gc*rc/(1 + rc); empty = gh/(1 + rh) + gc/(1 + rc)
    f = fill/(fill + empty)
    Jh = E1*gh*((1 - f)*rh/(1 + rh) - f/(1 + rh))               # energy per unit time leaving the hot plate
    Jc = E1*gc*((1 - f)*rc/(1 + rc) - f/(1 + rc))               # ... leaving the cold plate
    return f, Jh, Jc
f, Jh, Jc = two(1.3, 0.9, 0.3); f2, Jh2, Jc2 = two(-1.3, 0.9, 0.3); f3, Jh3, Jc3 = two(1.3, 0.5, 0.5)
ok("5. one slot between a plate at T = 0.9 and one at 0.3: its filling %.4f lies between %.4f and %.4f; energy leaves the hot plate "
   "at %.5f and enters the cold one at the same rate (sum %.1e), for E = +1.3 and for E = -1.3 (%.5f); at equal temperatures the flow is %.1e"
   % (f, fermi(1.3, 0.3), fermi(1.3, 0.9), Jh, abs(Jh + Jc), Jh2, abs(Jh3)),
   fermi(1.3, 0.3) < f < fermi(1.3, 0.9) and Jh > 0 and Jh2 > 0 and abs(Jh + Jc) < 1e-14 and abs(Jh3) < 1e-14)

# ---------- 6. for the vertex notes ----------
d = max(abs(fermi(-x, 1/t) - fermi(x, 1/t) - np.tanh(x*t/2)) for x in (0.4, 1.0, 2.5) for t in (0.5, 2.0, 9.0))
ok("6. f(-w) - f(+w) = tanh(w tau/2) to %.1e; it is %.4f, %.4f, %.6f at w tau = 1, 3, 12: the sign (Pi_- - Pi_+) of the settled "
   "configuration is its long-clock value" % (d, np.tanh(0.5), np.tanh(1.5), np.tanh(6.0)), d < 1e-14)

print("\nALL PASS" if not fails else "\nFAILED: %d" % len(fails))
