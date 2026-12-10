"""one_plane_on_eight_counters.py
Ord (Frontiers in Physics 11, 1286030, 2023): a free particle "does not change momentum, thus remaining in a single spacetime plane", the plane of the
time axis and the direction n. Question (27 Nov): is that plane the bivector reading of the eight counters?
Matrices of the draft's IV.4 (5). On a wave vector k n:  G = -ck (n.A) JJ + a T."""
import numpy as np
ok=True
def check(n,c):
    global ok; print(("PASS " if c else "FAIL ")+n); ok=ok and bool(c)
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1.,-1.,1.]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); A=[Ax,Ay,Az]; I4=np.eye(4)
I2=np.eye(2); J2=np.array([[0,-1],[1,0]],float); big=lambda M: np.kron(I2,M); JJ=np.kron(J2,I4); I8=np.eye(8)
rng=np.random.default_rng(7); n=rng.normal(size=3); n/=np.linalg.norm(n); a,c,k=1.3,1.0,0.9
nA=sum(ni*Ai for ni,Ai in zip(n,A)); G=-c*k*big(nA)@JJ+a*big(T)
R=[Ay@Az,Az@Ax,Ax@Ay]; nR=sum(ni*Ri for ni,Ri in zip(n,R))
check("1 the three A_k have square +1 (the planes of t and one direction: boosts); their products A_iA_j have square -1 (the planes of space: rotations)",
      all(np.allclose(M@M,I4) for M in A) and all(np.allclose(M@M,-I4) for M in R))
check("2 a free walker with wave vector k n uses ONE of them only: G is built from n.A, the flip and JJ", np.allclose(G,-c*k*big(nA)@JJ+a*big(T)) and np.allclose(nA@nA,I4))
check("3 the plane across n, n.R, has square -1 and commutes with n.A, with the flip and so with G", np.allclose(nR@nR,-I4) and np.allclose(nR@nA,nA@nR) and np.allclose(nR@T,T@nR) and np.allclose(big(nR)@G,G@big(nR)))
S=JJ@big(nR)                                    # the turn JJ against the turn in the plane across n
check("4 JJ times that turn has square +1 and commutes with G: it sorts the eight counters into two sets of four that G never mixes", np.allclose(S@S,I8) and np.allclose(S@G,G@S))
w,V=np.linalg.eigh(S); Vp=V[:,w>0]; Vm=V[:,w<0]
Gp=Vp.T@G@Vp; Gm=Vm.T@G@Vm
check("5 each set of four is the one-dimensional walk on four counters: its step has square -(c^2k^2+a^2) and is made of one direction matrix and one flip",
      Vp.shape[1]==4 and Vm.shape[1]==4 and np.allclose(Gp@Gp,-(c*c*k*k+a*a)*np.eye(4)) and np.allclose(Gm@Gm,-(c*c*k*k+a*a)*np.eye(4)) and np.allclose(Vp.T@G@Vm,0))
# the 1+1 four-counter step has the same spectrum and the same structure: compare invariants
A1=np.kron(I2,np.diag([1.,-1.])); T1=np.kron(I2,J2.T); J1=np.kron(J2,I2); G1=-c*k*A1@J1+a*T1
ev=lambda M: np.sort(np.linalg.eigvals(M).imag)
re0=lambda M: np.allclose(np.linalg.eigvals(M).real,0)
check("6 and it has the turning rates of III.15e's step on one wave: +-i w, each twice", np.allclose(ev(Gp),ev(G1)) and np.allclose(ev(Gm),ev(G1)) and re0(Gp) and re0(Gm) and np.allclose(ev(G1),[-np.sqrt(c*c*k*k+a*a)]*2+[np.sqrt(c*c*k*k+a*a)]*2))
# two different wave vectors: the planes differ, and the sorting of 4 is not the same
n2=rng.normal(size=3); n2/=np.linalg.norm(n2); nR2=sum(ni*Ri for ni,Ri in zip(n2,R)); S2=JJ@big(nR2)
check("7 for another direction the plane is another one and the sorting into two sets is another one: a walker with two wave vectors is not in one plane", not np.allclose(S@S2,S2@S))
print("ALL PASS" if ok else "SOME FAILED")
