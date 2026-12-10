"""Does an effective flip rate a_eff = a + V absorb the push?  (24-25 Nov 2026.)   Four real counters, III.15e's matrices, hbar = c = 1.
Own-clock step on a tilt s with a push V:  M = -s A + a S - V A J.
 1. M M = a^2 + (s + V J)^2: the square of the rate along x is a^2 plus the square of the rate in t, and the push sits with the rate in t
 2. absorbing it into the flip rate would be M' = -s A + (a + V) S, with M' M' = s^2 + (a + V)^2: a different matrix
 3. they agree exactly where V.4 says: a pattern at rest (no change along x): then the rate in t is a turn at a + V (equal amounts forward and backward)
    or a - V (opposite amounts), so (energy)^2 = a_eff^2
 4. between the walls they give different answers: the push changes the filled half's energy at order V^2; the same V put into the flip rate changes it at order V
"""
import numpy as np
from scipy.integrate import quad
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
A=np.diag([1.,-1,1,-1]); S=np.kron(np.eye(2),np.array([[0,1],[1,0.]])); T=np.kron(np.eye(2),np.array([[0,1],[-1,0.]]))
J=np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]],float); I4=np.eye(4)
a,s,V=1.3,0.7,0.4
M=-s*A+a*S-V*A@J; Mp=-s*A+(a+V)*S
ok("1. M M = a^2 + (s + V J)^2 = (a^2 + s^2 - V^2) 1 + 2 s V J", np.allclose(M@M,a*a*I4+(s*I4+V*J)@(s*I4+V*J)) and np.allclose(M@M,(a*a+s*s-V*V)*I4+2*s*V*J))
ok("2. with the push put into the flip rate: M' M' = (s^2 + (a+V)^2) 1; M M - M' M' is not zero (largest entry %.3f)"%np.max(np.abs(M@M-Mp@Mp)), np.allclose(Mp@Mp,(s*s+(a+V)**2)*I4) and np.max(np.abs(M@M-Mp@Mp))>0.1)
Gt=a*T-V*J; JT=J@T; Ps=(I4+JT)/2; Pd=(I4-JT)/2
ok("3. at rest, reading in t (V.4 (1), (2)): on equal amounts forward and backward dr/dt = -(a+V) J r; on opposite amounts dr/dt = +(a-V) J r; (d/dt)^2 = -(a+-V)^2",
   np.allclose(Gt@Ps,-(a+V)*J@Ps) and np.allclose(Gt@Pd,(a-V)*J@Pd) and np.allclose(Gt@Gt@Ps,-(a+V)**2*Ps) and np.allclose(Gt@Gt@Pd,-(a-V)**2*Pd))
d=1.0
def gap(aa): 
    k=lambda x: np.hypot(x,aa); return -(1/np.pi)*quad(lambda x: np.log(1+(k(x)-aa)/(k(x)+aa)*np.exp(-2*k(x)*d)),0,60)[0]
dm=[gap(1.3+v)-gap(1.3) for v in (0.05,0.1)]; dp=[0.00081209*(v/0.1)**2 for v in (0.05,0.1)]
ok("4. gap part of the filled half's energy, a d = 1.3: V = 0.05, 0.1 put into the flip rate: %s (ratio %.2f: first order); as a push (+V, -V on the halves): %s (ratio 4: second order)"
   %(np.round(dm,6),dm[1]/dm[0],np.round(dp,6)), 1.7<dm[1]/dm[0]<2.2)
E=0.9
ME=(E-V)*A@J+a*S   # the step along x for a pattern that turns in t at the rate E (dr/dt = -E J r): s -> -E J, and J commutes with A and S
ok("5. for a pattern turning in t at the rate E: M M = (a^2 - (E - V)^2) 1; nothing changes along x (M M = 0) exactly at E = V + a and E = V - a: both moved by V, the gap 2a kept",
   np.allclose(J@A,A@J) and np.allclose(J@S,S@J) and np.allclose(ME@ME,(a*a-(E-V)**2)*I4)
   and all(np.allclose(((e-V)*A@J+a*S)@((e-V)*A@J+a*S),0) for e in (V+a,V-a)))
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
