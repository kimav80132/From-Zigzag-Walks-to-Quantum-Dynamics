"""Checks for the draft's block "Proposed for III.15a (B) and VI.1: the return leg and the two pairings, step by step" (22 Nov 2026).
The 1+1 walk of III.15a (A) on a ring: one tick = shift H (forward counter one site right, backward counter one site left), then the coin
R = cos(theta) 1 + sin(theta) T.  Index = 2*site + (0 forward, 1 backward).  U = (R H)^N.
 A1  S H S = H^-1;  S R^T S = R                                                           (1)-(3)
 A2  U^-1 = S (H R)^N S                                                                   (4)
 B1  S S = 1, T T = -1, T = A_z S                                                         (5)
 B2  closed event: (U^-1 U)[A,A] = 1; through an absorber X: (U^-1)[A,X] U[X,A] = U[X,A]^2   (6)
 B3  the same loop closed with the flip, as a wall closes it: T (H R)^N T = - A_z U^-1 A_z                       (7)
 B4  so the loop through X is - e_A e_X U[X,A]^2; summed over absorbers - e_A (P_+ - P_-), the net count              (7)
 C1  D - E = the 2x2 determinant of the two readings; D + E = its permanent               (8)-(9)
 C2  both walkers at one absorber: D = E; (D - E)^2 = 0, (D + E)^2 = 4 D^2
 D1  D^2 = two closed loops; D E = one closed loop A1 -> X1 -> A2 -> X2 -> A1             (10)-(11)
     and W = D^2 + E^2 +- 2 D E (12)
 D2  summed over the absorbers the one-loop term is (U^T U)[A1,A2] (U^T U)[A2,A1] = 0 for two different emitters; total 2 for either sign
 D3  with the wall rule at all four ends D^2, E^2 and D E are each multiplied by e_A1 e_A2 e_X1 e_X2: the same factor
"""
import numpy as np
fails=[]
def ok(m,c):
    print(("PASS  " if c else "FAIL  ")+m)
    if not c: fails.append(m)
n=12; th=0.37; N=7; dim=2*n
H=np.zeros((dim,dim))
for x in range(n):
    H[2*((x+1)%n),2*x]=1; H[2*((x-1)%n)+1,2*x+1]=1
T2=np.array([[0,1],[-1,0]],float); S2=np.array([[0,1],[1,0]],float); Az2=np.diag([1.,-1]); R2=np.cos(th)*np.eye(2)+np.sin(th)*T2
I=np.eye(n); T=np.kron(I,T2); S=np.kron(I,S2); R=np.kron(I,R2); U=np.linalg.matrix_power(R@H,N); Ui=np.linalg.inv(U)
ok("A1  S H S = H^-1; S R^T S = R", np.allclose(S@H@S,np.linalg.inv(H)) and np.allclose(S2@R2.T@S2,R2))
ok("A2  U^-1 = S (H R)^N S (largest difference %.0e)"%np.max(np.abs(Ui-S@np.linalg.matrix_power(H@R,N)@S)), np.allclose(Ui,S@np.linalg.matrix_power(H@R,N)@S))
ok("B1  S S = 1, T T = -1, T = A_z S", np.allclose(S2@S2,np.eye(2)) and np.allclose(T2@T2,-np.eye(2)) and np.allclose(T2,Az2@S2))
A1=2*3; A2=2*5
through=np.array([Ui[A1,X]*U[X,A1] for X in range(dim)])
ok("B2  (U^-1 U)[A,A] = %.12f; through each absorber (U^-1)[A,X] U[X,A] = U[X,A]^2 (largest difference %.0e)"%((Ui@U)[A1,A1],np.max(np.abs(through-U[:,A1]**2))),
   abs((Ui@U)[A1,A1]-1)<1e-12 and np.allclose(through,U[:,A1]**2))
def P(i):
    p=np.zeros((dim,dim)); p[i,i]=1; return p
Az=np.kron(I,Az2); back=np.linalg.matrix_power(H@R,N); TR=T@back@T
ok("B3  T (H R)^N T = - A_z U^-1 A_z (largest difference %.0e)"%np.max(np.abs(TR+Az@Ui@Az)), np.allclose(TR,-Az@Ui@Az))
eX=np.array([1 if X%2==0 else -1 for X in range(dim)]); loop=np.array([TR[A1,X]*U[X,A1] for X in range(dim)]); Pp=np.sum(U[0::2,A1]**2); Pm=np.sum(U[1::2,A1]**2)
ok("B4  loop through X = - e_A e_X U[X,A]^2 (largest difference %.0e); same-sense absorbers add to %+.4f = -P_+, the others to %+.4f = +P_-; sum %+.4f = -(P_+ - P_-)"
   %(np.max(np.abs(loop+eX*U[:,A1]**2)),loop[0::2].sum(),loop[1::2].sum(),loop.sum()), np.allclose(loop,-eX*U[:,A1]**2) and abs(loop.sum()+(Pp-Pm))<1e-12 and abs(Pp+Pm-1)<1e-12)
Q1=U[:,A1]; Q2=U[:,A2]; worst=0; w2=0; w3=0
for X1 in range(dim):
    for X2 in range(dim):
        D=Q1[X1]*Q2[X2]; E=Q1[X2]*Q2[X1]; M=np.array([[Q1[X1],Q1[X2]],[Q2[X1],Q2[X2]]])
        worst=max(worst,abs(D-E-np.linalg.det(M)),abs(D+E-(M[0,0]*M[1,1]+M[0,1]*M[1,0])))
        w2=max(w2,abs((U.T@P(X1)@U)[A1,A1]*(U.T@P(X2)@U)[A2,A2]-D*D)); w3=max(w3,abs((U.T@P(X2)@U@P(A2)@U.T@P(X1)@U)[A1,A1]-D*E))
ok("C1  D - E = determinant of the two readings, D + E = permanent, all %d pairs of absorbers (%.0e)"%(dim*dim,worst), worst<1e-14)
same=[(Q1[X]*Q2[X],) for X in range(dim)]
ok("C2  both at one absorber: D = E; sum over absorbers of (D - E)^2 = %.4f, of (D + E)^2 = %.4f = 4 sum D^2 = %.4f"
   %(sum((d[0]-d[0])**2 for d in same),sum((2*d[0])**2 for d in same),4*sum(d[0]**2 for d in same)), abs(sum((2*d[0])**2 for d in same)-4*sum(d[0]**2 for d in same))<1e-12 and sum(d[0]**2 for d in same)>0.05)
ok("D1  D^2 = (loop A1, X1) x (loop A2, X2) (%.0e); D E = one loop A1 -> X1 -> A2 -> X2 -> A1 (%.0e)"%(w2,w3), w2<1e-14 and w3<1e-14)
cross=sum(Q1[X1]*Q2[X2]*Q1[X2]*Q2[X1] for X1 in range(dim) for X2 in range(dim)); g=(U.T@U)[A1,A2]*(U.T@U)[A2,A1]
tot={s:sum((Q1[X1]*Q2[X2]+s*Q1[X2]*Q2[X1])**2 for X1 in range(dim) for X2 in range(dim)) for s in (1,-1)}
ok("D2  one-loop term summed over absorbers = %.1e = (U^T U)[A1,A2] (U^T U)[A2,A1] = %.1e; total %.6f (+), %.6f (-)"%(cross,g,tot[1],tot[-1]),
   abs(cross)<1e-12 and abs(g)<1e-12 and abs(tot[1]-2)<1e-12 and abs(tot[-1]-2)<1e-12)
worst=0
for B1,B2 in ((2*3,2*5),(2*3,2*5+1),(2*3+1,2*5+1)):
    for X1 in range(dim):
        for X2 in range(dim):
            e=np.prod([1 if i%2==0 else -1 for i in (B1,B2,X1,X2)]); D=U[X1,B1]*U[X2,B2]; E=U[X2,B1]*U[X1,B2]
            DD=(TR[B1,X1]*U[X1,B1])*(TR[B2,X2]*U[X2,B2]); EE=(TR[B1,X2]*U[X2,B1])*(TR[B2,X1]*U[X1,B2]); DE=U[X1,B1]*TR[B2,X1]*U[X2,B2]*TR[B1,X2]
            worst=max(worst,abs(DD-e*D*D),abs(EE-e*E*E),abs(DE-e*D*E))
ok("D3  wall rule at all four ends, 3 x 576 cases: D^2, E^2 and D E each times e_A1 e_A2 e_X1 e_X2 (largest difference %.0e)"%worst, worst<1e-14)
print("\nALL PASS" if not fails else "\nFAILED %d"%len(fails))
