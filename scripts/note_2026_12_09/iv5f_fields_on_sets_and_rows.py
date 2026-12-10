"""IV.5f (B), (C) (4), (E) 14 after the renaming: the fields E, B, s, p on the sets u, v, and the second sorting on the rows.
Fields in the order F = (E_x, E_y, E_z, B_x, B_y, B_z, s, p).  A derivative d_k acting on a pattern e^{i k.x} is the number i k_k; c = 1.
 1. the table of (B) on the sets is IV.5b (1) read the other way round (E = d, B = s, s = s_t, p = d_t):
    v_4 = B_y+E_x, -u_2 = B_y-E_x, v_1 = B_x-E_y, u_3 = B_x+E_y, u_1 = s+E_z, -v_3 = s-E_z, -u_4 = B_z+p, -v_2 = B_z-p;
    in each pair the first counter goes up z and the second goes down z
 2. on the sets the lines (flip T inside each set) are IV.5f (1) with the flip part (2), entry by entry
 3. the flip in the counters: u_1 <- +a u_3, u_3 <- -a u_1, u_4 <- -a u_2, u_2 <- +a u_4, the same for v
 4. (4) and (E) 14: with (3), s+E_z = (d_t - d_z)(phi - A_z) and s-E_z = (d_t + d_z)(phi + A_z) for a potential depending on z and t;
    with (12), phi - A_z = -(B_x+E_y)/a = -u_3/a
 5. the second sorting, on the rows: s = (f_0-b_0)/2, E_z = (f_0+b_0)/2, E_x = (f_x-b_x)/2, B_y = -(f_x+b_x)/2, E_y = (f_y-b_y)/2,
    B_x = (f_y+b_y)/2, B_z = (b_xy-f_xy)/2, p = -(f_xy+b_xy)/2: with the eight lines of IV.5a (11) it obeys IV.5f (1), and its flip part is
    d_t E = a B x z^ - a s z^,  d_t B = a E x z^ + a p z^,  d_t s = a E_z,  d_t p = -a B_z
 6. light polarized along x going up z (E_x = B_y, nothing else): on the sets all in v_4; on the rows all in b_x
 7. the two sortings of one and the same state are different fields: each field of the second is an equal mixture, with signs, of all eight of the first
"""
import numpy as np
Ax=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,-1,0]],float); Ay=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],float)
Az=np.diag([1.,-1,-1,1]); T=np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]],float); Z=np.zeros((4,4)); I8=np.eye(8)
ok=True
def say(n,c,m):
    global ok; ok&=bool(c); print(("PASS " if c else "FAIL ")+str(n)+" "+m)
EX,EY,EZ,BX,BY,BZ,S,P=range(8)
# IV.5b (1): n = (s_t,s_x,s_y,s_z | d_t,d_x,d_y,d_z) from X = (u | v)
u=lambda i:i-1; v=lambda i:3+i
def row(d):
    r=np.zeros(8)
    for k,c in d.items(): r[k]=c
    return r
nmat=np.array([row({u(1):.5,v(3):-.5}),row({v(1):.5,u(3):.5}),row({v(4):.5,u(2):-.5}),row({u(4):-.5,v(2):-.5}),
               row({v(2):.5,u(4):-.5}),row({v(4):.5,u(2):.5}),row({v(1):-.5,u(3):.5}),row({u(1):.5,v(3):.5})])
# F from n: E = d, B = s, s = s_t, p = d_t
Fsets=np.zeros((8,8)); Fsets[[BX,BY,BZ]]=nmat[1:4]; Fsets[S]=nmat[0]; Fsets[P]=nmat[4]; Fsets[[EX,EY,EZ]]=nmat[5:8]
inv=np.linalg.inv(Fsets)                       # X from F
def comb(d): return row(d)                     # a combination of field components
tab=[(v(4),+1,{BY:1,EX:1}),(u(2),-1,{BY:1,EX:-1}),(v(1),+1,{BX:1,EY:-1}),(u(3),+1,{BX:1,EY:1}),(u(1),+1,{S:1,EZ:1}),(v(3),-1,{S:1,EZ:-1}),(u(4),-1,{BZ:1,P:1}),(v(2),-1,{BZ:1,P:-1})]
A8s=[np.block([[M,Z],[Z,M]]) for M in (Ax,Ay,Az)]; T8s=np.block([[T,Z],[Z,T]])
c=all(np.allclose(sg*inv[i],comb(d)) for i,sg,d in tab) and all(A8s[2][i,i]==(1 if n%2==0 else -1) for n,(i,sg,d) in enumerate(tab))
say(1,c,"table of (B) on the sets; first counter of each pair goes up z, second down z")
# Maxwell with s, p on a pattern e^{i k.x}:  d_t E = curl B - grad s, d_t B = -curl E - grad p, d_t s = -div E, d_t p = -div B
def maxwell(k):
    M=np.zeros((8,8),complex); ik=1j*np.array(k)
    def curl_into(rows,cols,sign):
        eps=[(0,1,2),(1,2,0),(2,0,1)]
        for a_,b_,c_ in eps:
            M[rows[a_],cols[c_]]+=sign*ik[b_]; M[rows[a_],cols[b_]]-=sign*ik[c_]
    E=[EX,EY,EZ]; B=[BX,BY,BZ]
    curl_into(E,B,+1); curl_into(B,E,-1)
    for j in range(3): M[E[j],S]-=ik[j]; M[B[j],P]-=ik[j]; M[S,E[j]]-=ik[j]; M[P,B[j]]-=ik[j]
    return M
# flip part (2) of IV.5f: d_t E = -a E x x^ - a p x^, d_t B = +a B x x^ - a s x^, d_t s = +a B_x, d_t p = +a E_x
flip2=np.zeros((8,8)); # E x x^ = (0, E_z, -E_y); B x x^ = (0, B_z, -B_y)
flip2[EY,EZ]=-1; flip2[EZ,EY]=+1; flip2[EX,P]=-1; flip2[BY,BZ]=+1; flip2[BZ,BY]=-1; flip2[BX,S]=-1; flip2[S,BX]=+1; flip2[P,EX]=+1
rng=np.random.default_rng(4); k=rng.normal(size=3); a=0.9
Ls=-1j*sum(k[j]*A8s[j] for j in range(3))+a*T8s
say(2,np.allclose(Fsets@Ls@inv,maxwell(k)+a*flip2),"sets: the lines are (1) with the flip part (2)")
# 3
c=np.allclose(T[0],[0,0,1,0]) and np.allclose(T[2],[-1,0,0,0]) and np.allclose(T[3],[0,-1,0,0]) and np.allclose(T[1],[0,0,0,1])
say(3,c,"flip inside a set: u_1 <- +u_3, u_3 <- -u_1, u_4 <- -u_2, u_2 <- +u_4 (times a)")
# 4: potential depending on z, t: phi, A_z patterns with (w, kz): d_t -> -i w ... use symbols numerically
w,kz=rng.normal(size=2); dt,dz=-1j*w,1j*kz; phi,Azp=rng.normal(size=2)+1j*rng.normal(size=2)
Ez=-dz*phi-dt*Azp; s_=dt*phi+dz*Azp
c4=np.isclose(s_+Ez,(dt-dz)*(phi-Azp)) and np.isclose(s_-Ez,(dt+dz)*(phi+Azp))
F=rng.normal(size=8); phi12=-F[BX]/a; Az12=F[EY]/a; X=inv@F
c4&=np.isclose(phi12-Az12,-X[u(3)]/a)
say(4,c4,"(4): s+E_z = (d_t-d_z)(phi-A_z), s-E_z = (d_t+d_z)(phi+A_z); (12): phi - A_z = -u_3/a")
# 5 rows
f0,fx,fy,fxy,b0,bx,by,bxy=range(8)
Frows=np.zeros((8,8)); Frows[S]=row({f0:.5,b0:-.5}); Frows[EZ]=row({f0:.5,b0:.5}); Frows[EX]=row({fx:.5,bx:-.5}); Frows[BY]=row({fx:-.5,bx:-.5})
Frows[EY]=row({fy:.5,by:-.5}); Frows[BX]=row({fy:.5,by:.5}); Frows[BZ]=row({bxy:.5,fxy:-.5}); Frows[P]=row({fxy:-.5,bxy:-.5})
A8r=[np.block([[Ax,Z],[Z,Ax]]),np.block([[Ay,Z],[Z,Ay]]),np.block([[Az,Z],[Z,-Az]])]; T8r=np.block([[Z,Az],[-Az,Z]])
Lr=-1j*sum(k[j]*A8r[j] for j in range(3))+a*T8r
flipr=np.zeros((8,8))   # E <- B x z^ - s z^ ; B <- E x z^ + p z^ ; s <- E_z ; p <- -B_z.  V x z^ = (V_y, -V_x, 0)
flipr[EX,BY]=1; flipr[EY,BX]=-1; flipr[EZ,S]=-1; flipr[BX,EY]=1; flipr[BY,EX]=-1; flipr[BZ,P]=1; flipr[S,EZ]=1; flipr[P,BZ]=-1
say(5,np.allclose(Frows@Lr@np.linalg.inv(Frows),maxwell(k)+a*flipr),"rows: the second sorting obeys (1), with the flip part d_t E = a B x z - a s z, d_t B = a E x z + a p z, d_t s = a E_z, d_t p = -a B_z")
# 6
Fl=np.zeros(8); Fl[EX]=1; Fl[BY]=1
Xs=inv@Fl; Yr=np.linalg.inv(Frows)@Fl
say(6,np.count_nonzero(np.abs(Xs)>1e-12)==1 and abs(Xs[v(4)])>0 and np.count_nonzero(np.abs(Yr)>1e-12)==1 and abs(Yr[bx])>0,"light polarized along x going up z: all in v_4 on the sets, all in b_x on the rows (amounts %.0f and %.0f)"%(Xs[v(4)],Yr[bx]))
# 7 link rows <- sets (IV.5a (13))
r2=np.sqrt(2); Lk=np.zeros((8,8))
for i,d in enumerate([{u(1):1,v(4):-1},{u(2):1,v(3):1},{u(3):1,v(2):-1},{u(4):1,v(1):1},{u(3):1,v(2):1},{v(1):1,u(4):-1},{u(1):1,v(4):1},{v(3):1,u(2):-1}]): Lk[i]=row(d)/r2
same=np.allclose(Lk@Ls@Lk.T,Lr)                      # the link carries the lines on the sets onto the lines on the rows
Mrel=Frows@Lk@inv                                     # fields of the second sorting from the fields of the first, for one state
say(7,same and np.allclose(Mrel@Mrel.T,np.eye(8)) and np.allclose(np.abs(Mrel),1/(2*r2)),"one state, two sortings: the link carries the lines on the sets onto the lines on the rows; each field of the second sorting is an equal mixture, with signs, of all eight of the first (every entry +-1/(2 sqrt 2)): not the same fields")
print("ALL PASS" if ok else "SOME FAIL")
