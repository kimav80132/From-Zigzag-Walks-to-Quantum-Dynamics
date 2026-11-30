# Go-and-come-back sums: Euler–Maclaurin, zeta and the Casimir energy

Nov 29, 2026 · @few4324

*Part 1 is the sum formula. Part 2 is the walk between two walls, and starts from the walk's equation. Part 3 is flips in the gap and three dimensions, in short, and real plates, in full. A reader who wants the walk can start at Part 2; it needs Part 1 only in its sections 9 and 11.*

## Part 1. The sum formula

**Letters of Part 1.** n is a far whole number, p the number of correction terms, j their index, r the power of x in a Taylor series, b the power in f(t) = t^b, and z the argument of zeta. The letters a and s are kept for the walk: a is the flip rate, and s a decay rate in t.

### A. The problem and the choice

S(x) = f(1) + f(2) + … + f(x) only means something when x is a whole number. Some sums have a closed form that removes the restriction: 1 + 2 + … + x = x(x + 1)/2 gives 3/8 at x = 1/2. The question is what to do when there is no closed form.

There is no unique answer. S(x) + c·sin(2πx) agrees with S at every whole number and obeys the same recursion, for any c. A value at x not whole is therefore a definition. This one is fixed by asking that three things true at whole x stay true at every x:

1. The recursion S(x) = S(x − 1) + f(x), in both directions.
2. The sum of a polynomial is the polynomial of one higher degree that gives the right values at whole x.
3. A term that tends to 0 as n grows at whole x is dropped at every x.

### B. Go, jump, come back

The value at x not whole is reached in three moves, each a use of the recursion. Pick a large whole number n.

1. **Go.** Sum out to n − 1: S(n − 1) = f(1) + … + f(n − 1).
2. **Jump.** Move x further: S(n − 1 + x) = S(n − 1) + f(n) + f(n + 1) + … + f(n + x − 1).
3. **Come back.** Step back n − 1 times: S(x) = S(n − 1 + x) − f(x + 1) − … − f(x + n − 1).

&#91;embedded content: go, jump, come back · 3 steps\]

Solid dots are the values at whole numbers. Open dots are reached by stepping back from S(n − 1 + x), and the last of them is S(x).

Together:

```latex
S(x)=\sum_{k=1}^{n-1}\big(f(k)-f(x+k)\big)+\sum_{k=0}^{x-1}f(n+k)
```

This is exact for whole x and any n. The first sum has no x in its limits, so it makes sense for any x. Only the jump still needs whole x, and it now sits at n, where f is simpler.

**f tends to 0.** The jump is x terms that each tend to 0, so it is dropped. This is the simplest form, and it is the one Part 2 uses in its section 11:

```latex
S(x)=\sum_{k=1}^{\infty}\big(f(k)-f(x+k)\big)
```

With f = 1/t this is the harmonic number at any x; at x = 1/2 it gives 2 − 2 ln 2 = 0.6137.

**f flattens out.** If f(t + 1) − f(t) tends to 0, as for ln t, the jump adds nearly the same amount f(n) at each of its x steps:

```latex
S(x)=\lim_{n\to\infty}\left[\sum_{k=1}^{n-1}\big(f(k)-f(x+k)\big)+x\,f(n)\right]
```

With f = ln this is Gauss's limit for ln(x!).

### C. The jump for general f

Three operators act on a function of t: the shift E f(t) = f(t + 1), the difference Δ = E − 1, and the derivative D = d/dt. Taylor's theorem is E = e^D, so E = e^D = 1 + Δ.

The jump is a geometric series in E, and expanding it in Δ gives terms that are polynomials in x:

```latex
\sum_{k=0}^{x-1}f(n+k)=\left.\frac{E^{x}-1}{E-1}\,f(t)\right|_{t=n}=\sum_{j=1}^{\infty}\binom{x}{j}\,\Delta^{j-1}f(n),
\qquad
\binom{x}{j}=\frac{x(x-1)\cdots(x-j+1)}{j!}
```

**How many terms.** If Δ^p f(t) tends to 0 as t grows, every term with j above p tends to 0 and is dropped:

```latex
S(x)=\lim_{n\to\infty}\left[\sum_{k=1}^{n-1}\big(f(k)-f(x+k)\big)+\sum_{j=1}^{p}\binom{x}{j}\,\Delta^{j-1}f(n)\right]
```

This is the videos' formula, and p = 0 and p = 1 are the two cases of section B. Taking more than p terms is allowed and converges faster in n.

| f(t) | Smallest p |
| --- | --- |
| 1/t | 0 |
| ln t, √t | 1 |
| t^(3/2) | 2 |
| t^b | the smallest whole number p ≥ 0 above Re b |

**Why the choice of polynomial does not matter.** The p terms are the sum of a polynomial that approximates f near n. Müller and Schleicher's definition asks only for that, and the limit is the same whichever such polynomials are used (Definitions 2 and 3 of [arXiv:math/0502109](https://arxiv.org/abs/math/0502109); the independence is stated in the remark after Definition 3, without a proof there). Two choices are used below:

| Polynomial near n | The jump becomes | Name |
| --- | --- | --- |
| Newton's, through f(n), …, f(n + p − 1) | the sum of C(x, j)·Δ^(j−1) f(n), j = 1 … p | the formula above |
| Taylor's, of f at n, degree p − 1 | the sum of (B\_j(x) − B\_j)/j! · f^(j−1)(n), j = 1 … p | the Bernoulli-polynomial form |

### D. The Taylor series of S

Writing every term as a shift of f at t = 0 and taking e^(xD) − 1 out of the bracket leaves something that does not depend on x. Expanding that factor gives the Taylor series of S at 0.

```latex
\begin{aligned}
S(x)
&=\lim_{n\to\infty}\left[\sum_{k=1}^{n-1}\big(f(k)-f(x+k)\big)+\sum_{k=0}^{x-1}f(n+k)\right]\\[6pt]
&=\lim_{n\to\infty}\left.\left[\sum_{k=1}^{n-1}\big(1-e^{xD}\big)e^{kD}+\frac{e^{xD}-1}{e^{D}-1}\,e^{nD}\right]f(t)\right|_{t=0}\\[6pt]
&=\lim_{n\to\infty}\left.\big(e^{xD}-1\big)\left[\frac{e^{nD}}{e^{D}-1}-\sum_{k=1}^{n-1}e^{kD}\right]f(t)\right|_{t=0}\\[6pt]
&=\sum_{r=1}^{\infty}\frac{x^{r}}{r!}\,\lim_{n\to\infty}\left[\sum_{j=0}^{\infty}\frac{B_j}{j!}\,f^{(r+j-1)}(n)-\sum_{k=1}^{n-1}f^{(r)}(k)\right]
\end{aligned}
```

Here B₁ = −1/2. The sum over j is asymptotic, so it is read cut at some J; the cut-off part goes to 0 as n grows. Moving the limit inside the sum over r is not justified here (section 15). For powers every coefficient is a zeta value:

```latex
\ln(x!)=-\gamma x+\sum_{r=2}^{\infty}\frac{(-1)^{r}\zeta(r)}{r}\,x^{r},
\qquad
\sum_{k=1}^{x}k^{b}=-\sum_{r=1}^{\infty}\binom{b}{r}\,\zeta(r-b)\,x^{r}
```

Both agree with the exact values at x = 1/2 to 25 digits. The series holds out to the nearest singular point of S: for ln t, 1/t and powers that are not whole that is x = −1. For f(t) = t the sum x(x + 1)/2 is a polynomial and the series is exact for every x.

### E. The same operator, without the Taylor step

Leaving the first sum alone and expanding only the jump gives closed forms in x that hold for any x.

```latex
\begin{aligned}
S(x)
&=\lim_{n\to\infty}\left[\sum_{k=1}^{n-1}\big(f(k)-f(x+k)\big)+\sum_{j=1}^{\infty}\binom{x}{j}\left.\Delta^{j-1}f(t)\right|_{t=n}\right]\\[6pt]
&=\lim_{n\to\infty}\left[\sum_{k=1}^{n-1}\big(f(k)-f(x+k)\big)+\sum_{j=1}^{\infty}\frac{B_j(x)-B_j}{j!}\left.D^{j-1}f(t)\right|_{t=n}\right]\\[6pt]
&=\lim_{n\to\infty}\left[\sum_{k=1}^{n-1}\big(f(k)-f(x+k)\big)+\int_{n}^{n+x}f(t)\,dt+\sum_{j=1}^{\infty}\frac{B_j}{j!}\left.\big(e^{xD}-1\big)D^{j-1}f(t)\right|_{t=n}\right]
\end{aligned}
```

Line 1 expands in Δ (Newton). Line 2 expands in D. Line 3 is the textbook Euler–Maclaurin formula for the jump. So the method is Euler–Maclaurin applied at the far point n, and its gain over applying it at the start of the sum comes from n alone.

| Order j | Newton coefficient | Bernoulli-polynomial coefficient |
| --- | --- | --- |
| 1 | x | x |
| 2 | x(x − 1)/2 | x(x − 1)/2 |
| 3 | x(x − 1)(x − 2)/6 | x(x − 1)(2x − 1)/12 |

**On a decaying function everything converges.** If f(t) = e^(−st) with s above 0, the shift is E = e^(−s), below 1, and every series above converges with no far point needed. For f = 1/t, which is the sum of e^(−st) over all s:

```latex
\sum_{k=1}^{x}\frac1k=\int_0^\infty\frac{1-e^{-sx}}{e^{s}-1}\,ds
```

Part 2 uses this in its sections 7 and 8, where s is a real weight on the walker's time. The earlier version of this document had a longer treatment of it, with a table of accuracy against plain Euler–Maclaurin. Both are left out.

### F. Zeta from the fractional sum

Zeta is the first Taylor coefficient of the fractional sum of a power: if S(x) is the sum of k^(1−z) from 1 to x, then ζ(z) = S′(0)/(z − 1).

**The case that converges.** For f(t) = t^b with b below 0 no correction term is needed. Differentiate term by term:

```latex
S(x)=\sum_{k=1}^{\infty}\big(k^{b}-(x+k)^{b}\big),\qquad S'(0)=-b\sum_{k=1}^{\infty}k^{b-1}=-b\,\zeta(1-b)
```

**With p correction terms.** The derivative of C(x, j) at x = 0 is (−1)^(j−1)/j:

```latex
\zeta(z)=\lim_{n\to\infty}\left[\sum_{k=1}^{n-1}\frac{1}{k^{z}}+\frac{1}{z-1}\sum_{j=1}^{p}\frac{(-1)^{j-1}}{j}\,\Delta^{j-1}n^{1-z}\right],\qquad \operatorname{Re}z>1-p
```

This is the second video's formula, and raising p continues zeta strip by strip.

**The operator D/Δ.** The same step applied to the operator of the jump gives the Δ form and the D form at once:

```latex
\left.\frac{d}{dx}\frac{E^{x}-1}{E-1}\right|_{x=0}=\frac{\ln E}{E-1}=\frac{D}{\Delta}
=\sum_{j=1}^{\infty}\frac{(-1)^{j-1}}{j}\Delta^{j-1}
=\sum_{j=0}^{\infty}\frac{B_j}{j!}D^{j}
```

```latex
\zeta(z)=\lim_{n\to\infty}\left[\sum_{k=1}^{n-1}\frac{1}{k^{z}}+\frac{n^{1-z}}{z-1}+\frac{1}{2n^{z}}+\frac{z}{12\,n^{z+1}}-\cdots\right]
```

The D form reaches the same zeta much faster: at n = 10 with five terms the error at z = 1/2 is 3.1 × 10⁻⁹ against 1.8 × 10⁻⁵. Part 2 meets D/Δ again in its section 11, with one round trip in the place of E.

**Negative whole numbers.** There the summand is a whole power, its sum is a polynomial in x, and the derivative at 0 is its linear coefficient. For z = −1:

```latex
\sum_{k=1}^{x}k^{2}=\frac{x^{3}}{3}+\frac{x^{2}}{2}+\frac{x}{6}
\quad\Longrightarrow\quad
\zeta(-1)=\frac{1}{z-1}\cdot\frac16=-\frac12\cdot\frac16=-\frac1{12}
```

So −1/12 is a coefficient of a polynomial, not a value of the endless sum 1 + 2 + 3 + …. In general the linear coefficient of the polynomial that sums k^h is the Bernoulli number B\_h (with B₁ = +1/2), and ζ(1 − h) = −B\_h/h.

### G. Zeta defined by the fractional sum

The fractional sum of k^b is finite for every b, so its Taylor coefficients can be taken as the definition of zeta. The line below is the Taylor expansion of the Hurwitz zeta function, ζ(−b) − ζ(−b, 1 + x), and it is a theorem (Corollary 14 of Müller and Schleicher):

```latex
\sum_{k=1}^{x}k^{b}=-\sum_{r=1}^{\infty}\binom{b}{r}\,\zeta(r-b)\,x^{r},
\qquad
\frac{d}{dx}\sum_{k=1}^{x}k^{b}=-b\,\zeta(1-b)+b\sum_{k=1}^{x}k^{b-1}
```

- It explains the values: a value such as −1/12 is what is left after the growing sum and the surviving corrections cancel.
- It is known: the explicit limit is the standard Euler–Maclaurin way to compute zeta. What is found here is a route to it through the fractional sum.
- It is fixed by the limit of section C, not by the recursion and the whole-number values alone (section A).

## Bridge: what Part 2 takes from Part 1

| From Part 1 | Where the walk uses it |
| --- | --- |
| the tag on a step, E = 1 + Δ = e^D (section C) | section 4, a tag on each tick; section 11, Pascal's rows against the exponential |
| a decaying function, E below 1 (section E) | sections 7 and 8, the real weight on the walker's time |
| the sum of f(t) = t, x(x + 1)/2, and the Bernoulli-polynomial coefficients (sections A, E) | section 9, the patterns moved by x places |
| Euler–Maclaurin: a sum is an integral plus terms at the ends (section E) | sections 9 and 10 |
| go and come back in its simplest form (section B) | section 11, the sum up to the gap L, for L not whole |
| D/Δ and its two expansions (section F) | section 11, round trips against a series in the gap |
| zeta as the Taylor coefficients of a sum up to some number (sections D, F, G) | section 11 |

In Part 1 the thing that is extended is the number of terms of a sum. In Part 2 it is the number of steps the walker's own clock takes to cross the gap.

## Part 2. The walk between two walls

## 1. The walk and its two counters

**The walk** ("Diffusion and Telegraph" III.1). Its clock is x. In each step Δx:

```latex
t\to t+\varepsilon\,\frac{\Delta x}{c},\qquad\varepsilon\to-\varepsilon\ \text{ with probability }\ \frac{a}{c}\,\Delta x
```

**Its counters** (III.2). P₊(t; x) and P₋(t; x) are the probabilities that the walker is at the time t, running forward or backward in time, when its clock reads x:

```latex
c\,\partial_x\begin{pmatrix}P_+\\P_-\end{pmatrix}=\begin{pmatrix}-\partial_t-a&a\\a&\partial_t-a\end{pmatrix}\begin{pmatrix}P_+\\P_-\end{pmatrix}
```

**The keep-going factor taken out** (III.5a). With Q = e^(ax/c)·P:

```latex
c\,\partial_x\begin{pmatrix}Q_+\\Q_-\end{pmatrix}=\begin{pmatrix}-\partial_t&a\\a&\partial_t\end{pmatrix}\begin{pmatrix}Q_+\\Q_-\end{pmatrix}
```

**The same two lines solved for the change in t** (III.5a (G)). The second line is multiplied by −1:

```latex
\partial_t\begin{pmatrix}Q_+\\Q_-\end{pmatrix}=-c\begin{pmatrix}1&0\\0&-1\end{pmatrix}\partial_x\begin{pmatrix}Q_+\\Q_-\end{pmatrix}+a\begin{pmatrix}0&1\\-1&0\end{pmatrix}\begin{pmatrix}Q_+\\Q_-\end{pmatrix}
```

**One tick of this** (III.15a (A)), on a lattice of sites one tick apart, c = 1. First the move: Q₊ goes one site to the right and Q₋ one site to the left. Then the coin, with θ = a times the tick:

```latex
\begin{pmatrix}Q_+\\Q_-\end{pmatrix}\ \to\ \begin{pmatrix}\cos\theta&\sin\theta\\-\sin\theta&\cos\theta\end{pmatrix}\begin{pmatrix}Q_+\\Q_-\end{pmatrix}
```

**The gap.** Between the two walls the flip rate is zero, a = 0. So P = Q there, the coin does nothing, and a tick is the move alone:

```latex
Q_+(t;x)=Q_+\big(t-x;\,0\big),\qquad Q_-(t;x)=Q_-\big(t+x;\,0\big)
```

From here on c = 1, the tick is 1, and L is the number of ticks a walker takes to cross the gap.

## 2. The wall, for the walker and for light

**The walker's wall** is a site where the flip is certain: the coin of section 1 with cos θ = 0 and sin θ = 1.

```latex
\begin{pmatrix}Q_+\\Q_-\end{pmatrix}\ \to\ \begin{pmatrix}0&1\\-1&0\end{pmatrix}\begin{pmatrix}Q_+\\Q_-\end{pmatrix}=\begin{pmatrix}Q_-\\-Q_+\end{pmatrix}
```

| At the | What arrives | Leaves as | Sign |
| --- | --- | --- | --- |
| right wall | Q₊ | Q₋ | −1 |
| left wall | Q₋ | Q₊ | +1 |

Written as a condition on the two counters at each wall:

```latex
\text{left wall:}\quad Q_+-Q_-=0\qquad\qquad\text{right wall:}\quad Q_++Q_-=0
```

**Light's wall** is a mirror: the two directions are swapped, with no sign ("Diffusion and Telegraph" IV.5g (6)). Light going one way and the other is a pair of counters with no flip rate (IV.5f); the same letters Q₊ and Q₋ are used for it here.

```latex
\begin{pmatrix}Q_+\\Q_-\end{pmatrix}\ \to\ \begin{pmatrix}0&1\\1&0\end{pmatrix}\begin{pmatrix}Q_+\\Q_-\end{pmatrix}=\begin{pmatrix}Q_-\\Q_+\end{pmatrix},\qquad\text{both walls:}\quad Q_+-Q_-=0
```

**A round trip** meets each wall once:

```latex
\text{walker:}\quad(-1)\,(+1)=-1\qquad\qquad\text{light:}\quad(+1)\,(+1)=+1
```

```latex
\begin{pmatrix}0&1\\-1&0\end{pmatrix}\begin{pmatrix}0&1\\-1&0\end{pmatrix}=\begin{pmatrix}-1&0\\0&-1\end{pmatrix},\qquad\begin{pmatrix}0&1\\1&0\end{pmatrix}\begin{pmatrix}0&1\\1&0\end{pmatrix}=\begin{pmatrix}1&0\\0&1\end{pmatrix}
```

This sign is the only difference between the two cases in everything that follows.

## 3. The table of one tick, written out

Take L = 3: the sites 0, 1, 2 and six amounts. List them in the order a walker meets them:

```latex
Q_+(0),\quad Q_+(1),\quad Q_+(2),\quad Q_-(2),\quad Q_-(1),\quad Q_-(0)
```

One tick moves each amount to the next place of this list. From Q₊(2) to Q₋(2) is the right wall, with −1. From Q₋(0) back to Q₊(0) is the left wall, with +1. The other four are the move.

&#91;embedded content: one round trip for three ticks to cross · six places, two walls\]

Read the picture upward. The walker spends one tick at each wall turning round, and is back where it started after six ticks.

**Follow one walker.** Put 1 in Q₊(0) and apply the tick six times:

| After tick | The walker is in | Amount | Rule used |
| --- | --- | --- | --- |
| 0 | Q₊(0) | +1 |  |
| 1 | Q₊(1) | +1 | move |
| 2 | Q₊(2) | +1 | move |
| 3 | Q₋(2) | −1 | right wall |
| 4 | Q₋(1) | −1 | move |
| 5 | Q₋(0) | −1 | move |
| 6 | Q₊(0) | −1 | left wall |

**The table U.** Column j says where the amount in place j goes, and with what sign. Each row of the table above is U applied once more to the column (1, 0, 0, 0, 0, 0):

```latex
U=\begin{pmatrix}0&0&0&0&0&1\\1&0&0&0&0&0\\0&1&0&0&0&0\\0&0&-1&0&0&0\\0&0&0&1&0&0\\0&0&0&0&1&0\end{pmatrix}
```

The −1 is the right wall. The 1 in the top corner is the left wall.

**Back in the starting place.** The entry of Uᵗ from a place A to the same place A is the amount found back in A after t ticks. The walker above is not in Q₊(0) after 1 to 5 ticks, and is there with −1 after 6. The same holds from each of the six places. With 1₆ the 6 by 6 identity:

```latex
\big(U^{t}\big)_{AA}=\begin{cases}(-1)^{m}&t=6m\\0&\text{otherwise}\end{cases}\qquad\qquad U^{6}=-\,1_6
```

For any L the list has 2L places, and 6 becomes 2L. The trace adds the six starting places:

```latex
\operatorname{Tr}U^{6}=-6,\qquad\operatorname{Tr}U^{12}=+6,\qquad\operatorname{Tr}U^{18}=-6,\qquad\operatorname{Tr}U^{t}=0\ \text{ for every other }t
```

**Light.** The same list and the same table, with +1 in place of the −1. The walker is back with +1, and U⁶ = +1₆.

## 4. All the ways back, with a tag on each tick

Write a tag u on every tick, so that an amount that has made t ticks carries uᵗ. The table with the tag is uU.

**A walker put in at A.** Add its returns to A over all numbers of ticks, with section 3's entries:

```latex
\sum_{t\ge0}u^{t}\big(U^{t}\big)_{AA}=1-u^{2L}+u^{4L}-u^{6L}+\dots=\frac{1}{1+u^{2L}}
```

| Term | What it is |
| --- | --- |
| 1 | it has not moved |
| −u^(2L) | one round trip, 2L ticks, sign −1 |
| +u^(4L) | two round trips |

For light every sign is +, and the sum is 1/(1 − u^(2L)).

**Nothing put in: the closed walks, each once.** For L = 3 the table with the tag, taken from the identity:

```latex
1_6-uU=\begin{pmatrix}1&0&0&0&0&-u\\-u&1&0&0&0&0\\0&-u&1&0&0&0\\0&0&u&1&0&0\\0&0&0&-u&1&0\\0&0&0&0&-u&1\end{pmatrix},\qquad\det\big(1_6-uU\big)=1+u^{6}
```

The 1 is no walker going round. The u⁶ is one walker going once round all six places. For any L:

```latex
\det\big(1-uU\big)=1+u^{2L}\quad\text{(walker)}\qquad\qquad\det\big(1-uU\big)=1-u^{2L}\quad\text{(light)}
```

**The two are tied by the traces.** The logarithm of the determinant is the sum of the closed walks, each divided by its number of ticks:

```latex
\ln\det\big(1-uU\big)=-\sum_{t\ge1}\frac{u^{t}}{t}\,\operatorname{Tr}U^{t}
```

For L = 3, with the traces of section 3:

```latex
-\Big[\frac{u^{6}}{6}(-6)+\frac{u^{12}}{12}(+6)+\frac{u^{18}}{18}(-6)+\dots\Big]=u^{6}-\frac{u^{12}}{2}+\frac{u^{18}}{3}-\dots=\ln\big(1+u^{6}\big)
```

The division by t is counting: a closed walk of t ticks has t places where it can be said to start, and the trace counts it at each of them. So m round trips are counted once, with 1/m.

|  | A walker put in | Nothing put in |
| --- | --- | --- |
| what is added | its returns to where it started | the closed walks, each once |
| the sum | 1/(1 + u^(2L)) | ln(1 + u^(2L)) |
| m round trips weigh | (−1)^m | (−1)^(m−1)/m |

## 5. The same count, written from wall to wall

Section 1's gap: what is in Q₊ at the right wall left the left wall L ticks earlier, and what is in Q₋ at the right wall will reach the left wall L ticks later. With the tag:

```latex
\begin{pmatrix}Q_+\\Q_-\end{pmatrix}_{x=L}=\begin{pmatrix}u^{L}&0\\0&u^{-L}\end{pmatrix}\begin{pmatrix}Q_+\\Q_-\end{pmatrix}_{x=0}
```

The left wall's condition, Q₊ − Q₋ = 0, is the column (1, 1) at x = 0. The right wall's condition says which combination must vanish at x = L.

**Walker**, right wall Q₊ + Q₋ = 0:

```latex
\begin{pmatrix}1&1\end{pmatrix}\begin{pmatrix}u^{L}&0\\0&u^{-L}\end{pmatrix}\begin{pmatrix}1\\1\end{pmatrix}=u^{L}+u^{-L}=u^{-L}\big(1+u^{2L}\big)=u^{-L}\,\det\big(1-uU\big)
```

**Light**, right wall Q₊ − Q₋ = 0:

```latex
\begin{pmatrix}1&-1\end{pmatrix}\begin{pmatrix}u^{L}&0\\0&u^{-L}\end{pmatrix}\begin{pmatrix}1\\1\end{pmatrix}=u^{L}-u^{-L}=-\,u^{-L}\big(1-u^{2L}\big)=-\,u^{-L}\,\det\big(1-uU\big)
```

So the number from wall to wall is the determinant of section 4, times u^(−L). The table and the two wall conditions are one statement.

## 6. A turn in t: the patterns that fit, and the Airy sum

**A pattern that turns in t.** Let the left wall hand the gap a pattern that turns by the angle ϑ at each tick. Its condition Q₊ − Q₋ = 0 gives, at x = 0:

```latex
Q_+=Q_-=\cos\vartheta t
```

Across the gap, with section 1's two lines:

```latex
x=L:\qquad Q_++Q_-=2\cos(\vartheta L)\,\cos\vartheta t,\qquad Q_+-Q_-=2\sin(\vartheta L)\,\sin\vartheta t
```

The right wall's condition then picks the angles:

```latex
\text{walker:}\ \ \cos(\vartheta L)=0,\ \ \vartheta_j=\Big(j-\tfrac12\Big)\frac{\pi}{L}\qquad\qquad\text{light:}\ \ \sin(\vartheta L)=0,\ \ \vartheta_j=j\,\frac{\pi}{L}
```

These are the patterns that fit. They are the turn angles of the table U: the turns u at which the determinant of section 4 is zero, u^(2L) = −1 for the walker and u^(2L) = +1 for light. For L = 3 the walker's six are π/6, π/2, 5π/6, 7π/6, 3π/2 and 11π/6.

**Walls that let a part through: the Airy sum.** Let the two wall sites have a coin angle θ below a right angle. A wall then passes cos θ of an amount and sends back sin θ. One round trip multiplies an amount by −sin²θ and takes 2L ticks. A pattern sent in from the left comes out on the right in pieces: straight through, after one round trip, after two, and so on. The amounts add:

```latex
\cos^{2}\theta\,\Big[1-\sin^{2}\theta\,u^{2L}+\sin^{4}\theta\,u^{4L}-\dots\Big]=\frac{\cos^{2}\theta}{1+\sin^{2}\theta\,u^{2L}}
```

What comes out is the square of this, with u a turn by ϑ per tick:

```latex
\frac{\cos^{4}\theta}{\big|1+\sin^{2}\theta\,e^{2i\vartheta L}\big|^{2}}
```

This is the Airy formula. Its peaks are at the angles (j − 1/2)π/L, the patterns that fit, and every peak has the same height. When the walls let nothing through, sin θ = 1, the bracket is the sum of section 4, 1/(1 + u^(2L)).

So the walk between two walls and light in an interferometer add the same round trips. A walker or a wave put in adds them as 1/(1 − x). The gap with nothing put in adds them as ln(1 − x), with x what one round trip multiplies by.

## 7. The walk run along x, from wall to wall: what has settled and what has not

*The picture first.* Section 6 ran the walk along t. There both walls are present at every tick, and the answer is which patterns fit. This section runs the same equation along x. The equation gives the change along x, so what comes out of one stretch is what goes into the next. So the way is: find what the gap does, find what a wall does, and multiply them in the order in which the walker meets them. Each of these matrices is a count of paths.

**The equation** ("Diffusion and Telegraph" III.5a (F), with c = 1):

```latex
\partial_x\begin{pmatrix}Q_+\\Q_-\end{pmatrix}=\begin{pmatrix}-\partial_t&a\\a&\partial_t\end{pmatrix}\begin{pmatrix}Q_+\\Q_-\end{pmatrix}
```

Between two walls it is this same equation. Only the flip rate a changes with x: it is large in the walls and 0 in the gap.

**Step 1. The gap.** With a = 0 the two lines separate, and each counter only carries its shape along:

```latex
\partial_xQ_+=-\partial_tQ_+,\quad\partial_xQ_-=+\partial_tQ_-\qquad\Longrightarrow\qquad Q_+(t;L)=Q_+(t-L;0),\quad Q_-(t;L)=Q_-(t+L;0)
```

Written as a matrix:

```latex
\begin{pmatrix}e^{-L\partial_t}&0\\0&e^{+L\partial_t}\end{pmatrix},\qquad e^{-L\partial_t}f(t)=f(t)-L\,f'(t)+\frac{L^{2}}{2}f''(t)-\dots=f(t-L)
```

Here e^(∓L∂ₜ) is only a short way to write "shift in t by ∓L".

*As paths.* In the gap no path has a corner. There is one path that goes forward in t, and it lands L later. There is one that goes backward, and it lands L earlier.

**Step 2. A wall.** In a wall a = A, so large that the two ∂ₜ entries are dropped against it. Across a wall of thickness w:

```latex
\partial_x\begin{pmatrix}Q_+\\Q_-\end{pmatrix}=\begin{pmatrix}0&A\\A&0\end{pmatrix}\begin{pmatrix}Q_+\\Q_-\end{pmatrix}\quad\Longrightarrow\quad\begin{pmatrix}\cosh Aw&\sinh Aw\\\sinh Aw&\cosh Aw\end{pmatrix}\ \longrightarrow\ \frac{e^{Aw}}{2}\begin{pmatrix}1&1\\1&1\end{pmatrix}
```

Applied twice, the last matrix does the same as applied once:

```latex
\frac12\begin{pmatrix}1&1\\1&1\end{pmatrix}\cdot\frac12\begin{pmatrix}1&1\\1&1\end{pmatrix}=\frac12\begin{pmatrix}1&1\\1&1\end{pmatrix}
```

Whatever goes in, equal amounts come out.

*As paths.* A path in the wall has so many corners that the walker forgets which way it was going. This is the settling of the walk of section 1, done at once.

These are the only approximations of this section:

| Approximation | What is dropped | Does it change how the count depends on L? |
| --- | --- | --- |
| the wall is thick | the part that has not yet died inside the wall, of relative size e^(−2Aw) | no, when Aw is large |
| the wall answers at once | the first term in 1/A: the gap is longer by 1/A, the mean run between flips in the wall | by that much; nothing when AL is large |
| the wall does not blur | a path with many corners does not land at exactly its starting time: it is spread in t by about √(w/A) | no: this has no L in it |

The factor e^(Aw) has no L in it either. It is the wall's own, and it is left out from here on.

**Step 3. Wall, gap, wall.** Multiply in the order in which the walker meets them, in two steps:

```latex
\frac12\begin{pmatrix}1&1\\1&1\end{pmatrix}\begin{pmatrix}e^{-L\partial_t}&0\\0&e^{+L\partial_t}\end{pmatrix}=\frac12\begin{pmatrix}e^{-L\partial_t}&e^{+L\partial_t}\\e^{-L\partial_t}&e^{+L\partial_t}\end{pmatrix}
```

```latex
\frac12\begin{pmatrix}e^{-L\partial_t}&e^{+L\partial_t}\\e^{-L\partial_t}&e^{+L\partial_t}\end{pmatrix}\cdot\frac12\begin{pmatrix}1&1\\1&1\end{pmatrix}=\frac14\Big(e^{-L\partial_t}+e^{+L\partial_t}\Big)\begin{pmatrix}1&1\\1&1\end{pmatrix}
```

In plain words: the first wall makes the two amounts equal, the gap delivers one copy L later and the other L earlier, and the second wall adds the two. What reaches the far side from a shape f is f(t − L) + f(t + L).

*As paths.* From wall to wall there are two ways to cross: forward, landing L later, and backward, landing L earlier. The walls do not care which.

**Step 4. The tilt s: the walk seen by someone moving.** Take the walk where it has a flip rate a. Its chances are the amounts with the keep-going factor of section 1, P = e^(−ax)·Q. The x in that factor is the walker's own clock. Now let an observer move past at the speed v. In his x and t the amounts obey the same equation, with each counter rescaled by a fixed number ("Diffusion and Telegraph" III.15c). The keep-going factor looks different to him, because a slice of his, with his x fixed, is tilted against the walker's clock:

```latex
x_{\text{walker}}=\frac{x+v\,t}{\sqrt{1-v^{2}}}\qquad\Longrightarrow\qquad e^{-a\,x_{\text{walker}}}=e^{-\sqrt{s^{2}+a^{2}}\;x}\cdot e^{-s\,t},\qquad s=\frac{a\,v}{\sqrt{1-v^{2}}}
```

So for him the chances are the amounts times e^(−st), times a factor with no t in it. Adding the chances over his whole slice is adding the amounts over t with that weight:

```latex
\hat Q_\pm(x)=\int e^{-st}\,Q_\pm(t;x)\,dt
```

This defines s: the flip rate times v/√(1 − v²), which says how far his slice is tilted. The main document calls it the tilt and writes it ck (III.15d). The sections that follow call it the real weight. Added over t in this way, ∂ₜ becomes the number s, exactly:

```latex
\int e^{-st}\,\partial_tQ\,dt=s\int e^{-st}\,Q\,dt\qquad\Longrightarrow\qquad\partial_x\begin{pmatrix}\hat Q_+\\\hat Q_-\end{pmatrix}=\begin{pmatrix}-s&a\\a&s\end{pmatrix}\begin{pmatrix}\hat Q_+\\\hat Q_-\end{pmatrix}
```

This is not an approximation. It needs only that the flip rate does not depend on t and that the walk was started at one time. It does not hold for a pattern that lives for all t; those are section 6's.

**Step 5. The same sum between the walls.** Between the walls the same sum is taken, with one s for the walls and the gap. It can be taken at every x because the walls stand still. In a wall the flip rate is A, so there s is A v/√(1 − v²). In the gap there are no flips, and the gap only carries the sum across. The product of step 3 becomes a number:

```latex
e^{-L\partial_t}+e^{+L\partial_t}\ \to\ e^{-sL}+e^{+sL}
```

*As paths.* Each path is counted with the weight e^(−s × the time at which it lands). The forward crossing lands at +L and counts e^(−sL). The backward crossing lands at −L and counts e^(+sL). These are section 5's u^L and u^(−L), with u = e^(−s).

**Step 6. What the observer sees: two flip rates.** With the weight in, the matrix of step 4 is a walk with chances whose two senses flip at different rates, times one growth common to both:

```latex
\begin{pmatrix}-s&a\\a&s\end{pmatrix}=\sqrt{s^{2}+a^{2}}\begin{pmatrix}1&0\\0&1\end{pmatrix}+D\begin{pmatrix}-\alpha&\beta\\\alpha&-\beta\end{pmatrix}D^{-1},\qquad\alpha=\sqrt{s^{2}+a^{2}}+s,\quad\beta=\sqrt{s^{2}+a^{2}}-s,\quad D=\begin{pmatrix}1&0\\0&\beta/a\end{pmatrix}
```

For him forward flips to backward at the rate α, and backward flips to forward at the rate β. D only rescales the backward counter.

| From the two flip rates | It is | In the walk's words |
| --- | --- | --- |
| half the difference, s | the momentum | how unequal the two senses are |
| half the sum, √(s² + a²) | the energy | the rate along x |
| the product, a² | the mass | it does not change with s |
| the difference over the sum, s/√(s² + a²) | the speed v | the share in one sense less the share in the other, once the walk has settled |

These are VI.7 (6) and III.15d (12) of the main document. With s = 0 both rates are a, and it is the walk of section 1. In the gap a = 0: the energy and the momentum are then the same number, and the speed is 1.

**Step 7. The same, path by path.** Cut x into short steps Δ. One step of the matrix of step 4 is

```latex
\begin{pmatrix}1-s\Delta&a\Delta\\a\Delta&1+s\Delta\end{pmatrix}:\qquad 1-s\Delta\ \text{ keep going forward},\qquad 1+s\Delta\ \text{ keep going backward},\qquad a\Delta\ \text{ turn}
```

Multiplying the steps adds over all the choices, one term for each zigzag. A zigzag that goes forward over a length f and backward over a length b lands at t = f − b, and its keep-going factors multiply to

```latex
(1-s\Delta)^{f/\Delta}\,(1+s\Delta)^{b/\Delta}\ \longrightarrow\ e^{-s(f-b)}=e^{-st}
```

So the s on the diagonal and the weight on each path are one thing. Counting the zigzags by their number of corners, as III.14 does, with f = (L + t)/2 and b = (L − t)/2:

```latex
\sum_{n\ge0}\frac12\,\frac{f^{n}b^{n}}{(n!)^{2}}\,a^{2n+1}=\frac a2\,I_0\!\Big(a\sqrt{L^{2}-t^{2}}\Big),\qquad\int_{-L}^{L}e^{-st}\,\frac a2\,I_0\!\Big(a\sqrt{L^{2}-t^{2}}\Big)\,dt=\frac{a\,\sinh\!\big(L\sqrt{s^{2}+a^{2}}\big)}{\sqrt{s^{2}+a^{2}}}
```

The right side is the off-diagonal entry of the matrix for a length L with flips. So the matrix with s in it is the count of zigzags, added over the times at which they land.

**What has settled and what has not.** The count of step 5 is

```latex
e^{-sL}+e^{+sL}=\underbrace{e^{sL}}_{\text{settled}}\cdot\underbrace{\big(1+e^{-2sL}\big)}_{\text{not settled}}
```

| Factor | What it is | When L grows |
| --- | --- | --- |
| e^(sL) | what open space has over the same length, with walls or without | grows with the length |
| 1 + e^(−2sL) | there only because of the walls: one trip across and back | goes to 1 |

The gap's matrix is diagonal, so in the gap the two counters never meet. The wall's matrix is the only one with entries off the diagonal, and those entries are the flip. They are what brings e^(−sL) and e^(+sL) into one sum. For light the right wall reads the row (1 −1) of section 5, and the count is −e^(sL)·(1 − e^(−2sL)).

The share of the count that has not settled:

```latex
\frac{e^{-2sL}}{1+e^{-2sL}}=\frac{1}{e^{2sL}+1}\quad\text{(walker)}\qquad\qquad\frac{e^{-2sL}}{1-e^{-2sL}}=\frac{1}{e^{2sL}-1}\quad\text{(light)}
```

The first is VI.8 (2) of "Diffusion and Telegraph" with the clock length 2L. The +1 and the −1 are the sign of the round trip.

**Why the momentum is needed.** Put s = 0. The gap's matrix is then the identity, and the count from wall to wall is 2 for every L. A walker that favours neither sense gives nothing that depends on the gap. All of the dependence on L comes from s different from 0.

**The two clocks.** The expression of step 3 is read in two ways:

| The walk is run | The two walls are | f(t − L) + f(t + L) gives |
| --- | --- | --- |
| along x (this section) | two steps on the way, each a matrix | a count: e^(−sL) + e^(+sL) |
| along t (section 6) | present at every tick: the two ends | the patterns that fit: the shapes for which it is zero |

So the count is zero exactly at the patterns that fit, and it is the product over them:

```latex
\cosh(sL)=\prod_{j\ge1}\Big(1+\frac{s^{2}}{\vartheta_j^{2}}\Big),\quad\vartheta_j=\Big(j-\tfrac12\Big)\frac{\pi}{L}\quad\text{(walker)}\qquad\qquad\frac{\sinh(sL)}{sL}=\prod_{j\ge1}\Big(1+\frac{s^{2}}{\vartheta_j^{2}}\Big),\quad\vartheta_j=j\,\frac{\pi}{L}\quad\text{(light)}
```

Section 11 uses this product to turn the sum over the patterns that fit into an integral over s.

## 8. A wall moved: the force is the bouncing sum

**Three walls.** The outer two are fixed. The middle one can move, with the gaps L₁ and L₂ on its two sides and L₁ + L₂ fixed. Section 7 for both gaps:

```latex
\big(e^{-sL_1}+e^{sL_1}\big)\big(e^{-sL_2}+e^{sL_2}\big)=e^{s(L_1+L_2)}\,\big(1+e^{-2sL_1}\big)\big(1+e^{-2sL_2}\big)
```

Moving the middle wall does not change the first factor. It changes the two brackets. So only the part that has not settled can give a force.

**The energy of one gap** is the logarithm of its bracket, added over the real weights s. The factor in front is what is put in (section 15), and the integral over s is shown in section 11:

```latex
E=-\frac{1}{\pi}\int_0^\infty\ln\big(1+e^{-2sL}\big)\,ds\quad\text{(walker)}\qquad\qquad E=+\frac{1}{2\pi}\int_0^\infty\ln\big(1-e^{-2sL}\big)\,ds\quad\text{(light)}
```

**The force** on a wall is minus the change of E with L. The logarithm's derivative is a plain sum over round trips:

```latex
-\frac{\partial}{\partial L}\ln\big(1+e^{-2sL}\big)=\frac{2s\,e^{-2sL}}{1+e^{-2sL}}=2s\,\big(e^{-2sL}-e^{-4sL}+e^{-6sL}-\dots\big)
```

Each term is one more round trip, which is one more hit on the wall. The 1/m of section 4 is gone: this is the sum for a walker put in, the Airy kind. With the integral of s·e^(−2msL) over s equal to 1/(2mL)²:

```latex
\text{walker:}\quad F=-\frac{2}{\pi}\int_0^\infty s\,\big(e^{-2sL}-e^{-4sL}+\dots\big)\,ds=-\frac{1}{2\pi L^{2}}\Big(1-\frac14+\frac19-\dots\Big)=-\frac{1}{2\pi L^{2}}\cdot\frac{\pi^{2}}{12}=-\frac{\pi}{24L^{2}}
```

```latex
\text{light:}\quad F=-\frac{1}{\pi}\int_0^\infty s\,\big(e^{-2sL}+e^{-4sL}+\dots\big)\,ds=-\frac{1}{4\pi L^{2}}\Big(1+\frac14+\frac19+\dots\Big)=-\frac{1}{4\pi L^{2}}\cdot\frac{\pi^{2}}{6}=-\frac{\pi}{24L^{2}}
```

The sum for light is the Basel sum. The walker's is the same sum with alternating signs. Both forces pull the two walls together.

**The middle wall of the three:**

```latex
F=-\frac{\pi}{24L_1^{2}}+\frac{\pi}{24L_2^{2}}
```

It goes toward the nearer wall.

**One walker alone pushes the walls apart; the pull comes from the closed paths.** A walker put in the pattern j has the rate (j − 1/2)π/L. It falls as L grows, so the walker pushes the walls out. A wave of light in the mode n does the same, with nπ/L. The pull −π/24L² is the gap with nothing put in.

## 9. The energy, by returns and by turn angles

**By returns.** The bracket of section 8 is the determinant of section 4 at u = e^(−s). Put in its logarithm as the sum of closed walks, and use that the integral of e^(−st) over s is 1/t:

```latex
E=-\frac1\pi\int_0^\infty\ln\det\big(1-e^{-s}U\big)\,ds=\frac1\pi\sum_{t\ge1}\frac{\operatorname{Tr}U^{t}}{t^{2}}\quad\text{(walker)}\qquad\qquad E=-\frac{1}{2\pi}\sum_{t\ge1}\frac{\operatorname{Tr}U^{t}}{t^{2}}\quad\text{(light)}
```

One 1/t is the t places where a closed walk can start. The other is the adding over the real weights. For L = 3, with the traces of section 3:

```latex
E=\frac1\pi\Big[\frac{-6}{6^{2}}+\frac{+6}{12^{2}}+\frac{-6}{18^{2}}+\dots\Big]=-\frac{1}{6\pi}\Big(1-\frac14+\frac19-\dots\Big)=-\frac{1}{6\pi}\cdot\frac{\pi^{2}}{12}=-\frac{\pi}{72}
```

For any L, with the tick kept and nothing set aside:

```latex
E=-\frac{\pi}{24L}\quad\text{(walker)}\qquad\qquad E=-\frac{1}{2\pi}\sum_{m\ge1}\frac{2L}{(2mL)^{2}}=-\frac{1}{4\pi L}\cdot\frac{\pi^{2}}{6}=-\frac{\pi}{24L}\quad\text{(light)}
```

**By turn angles.** A pattern that turns by ϑ per tick is back after t ticks turned by tϑ, so the trace is the sum of cos(tϑ) over the 2L turn angles of section 6. Each angle then has a weight:

```latex
E=\sum_{j=1}^{2L}w(\vartheta_j)\quad\text{(walker)},\qquad w(\vartheta)=\frac1\pi\sum_{t\ge1}\frac{\cos(t\vartheta)}{t^{2}}
```

**The weight is a parabola.** Its slope is the known series of the sawtooth, for ϑ between 0 and 2π:

```latex
w'(\vartheta)=-\frac1\pi\sum_{t\ge1}\frac{\sin(t\vartheta)}{t}=-\frac1\pi\cdot\frac{\pi-\vartheta}{2}=-\frac12+\frac{\vartheta}{2\pi}
```

Its value at 0 is the Basel sum, w(0) = (1/π)(π²/6). So:

```latex
w(\vartheta)=\frac{\pi}{6}-\frac{\vartheta}{2}+\frac{\vartheta^{2}}{4\pi},\qquad 0\le\vartheta\le2\pi
```

It has one corner, at ϑ = 0, where the slope goes from +1/2 (coming to 2π) back to −1/2. For a small tick, the two angles +ϑ and −ϑ of one pattern weigh together π/3 − ϑ + ϑ²/2π: a constant, minus the angle, plus a term of second order. That is "minus the rate of each pattern", the form the earlier version of this document started from.

**Euler–Maclaurin on the turn angles.** The 2L angles are equally spaced round the circle, by h = π/L. A sum over equally spaced points is the integral plus a term from the ends, and for a parabola that is exact:

```latex
\text{walker, midpoints }\big(j-\tfrac12\big)h:\qquad\sum_{j}w(\vartheta_j)=\frac1h\int_0^{2\pi}w\,d\vartheta-\frac{h}{24}\Big[w'(2\pi)-w'(0)\Big]=0-\frac{\pi}{24L}
```

```latex
\text{light, end points }jh:\qquad\sum_{j}w(\vartheta_j)=\frac1h\int_0^{2\pi}w\,d\vartheta+\frac{h}{12}\Big[w'(2\pi)-w'(0)\Big]=0+\frac{\pi}{12L},\qquad E=-\frac12\cdot\frac{\pi}{12L}
```

| Piece of the formula | In the walk |
| --- | --- |
| the integral | the part proportional to L; it is zero |
| 1/24 and 1/12 | the numbers of the midpoint rule and of the end-point rule: the walker's angles sit halfway between light's |
| the two ends | one place, the corner of w at ϑ = 0, where the slope jumps by 1 |
| h = π/L | the spacing of the patterns; as the gap grows the sum tends to the integral, and the energy is what is left at first order in h |

So the sum over round trips and the term at the corner are two ways of writing one thing: how far a sum over 2L points is from its integral.

**The sum formula of Part 1.** Move the 2L points by x places:

```latex
E(x)=\sum_{j=1}^{2L}w\big((j+x)h\big)=\frac{\pi}{2L}\Big[(x+1)^{2}-(x+1)+\tfrac16\Big],\qquad E(x)-E(0)=\frac{\pi}{L}\cdot\frac{x(x+1)}{2}
```

| In the sum formula | Here |
| --- | --- |
| S(x) = x(x + 1)/2, the sum of x terms of f(t) = t | the change of the energy when the patterns are moved by x places, in units of π/L |
| ζ(−1) = −1/12 | minus the energy at x = 0, in the same units |
| x = −1/2 | the walker's round trip, −1: E = −π/24L |
| x = 0 | a round trip +1 |
| the bracket | the second Bernoulli polynomial at x + 1 |
| the far end n | not there: with the tick kept the angles close into a circle |

## 10. The step made small

The walk is the limit of small steps, so the table with whole ticks is the walk before the limit. The limit is taken in the four steps of the derivation of 12 November, in its letters: ε is the tick, N = 2L the number of places, P = Nε the round trip, held fixed, and Δ = 2π/P the spacing of the patterns, so εΔN = 2π. The patterns are Ωⱼ = (j − 1/2)Δ.

**Step 1, exact and finite.** The return after n ticks, written over the patterns:

```latex
\big(U^{n}\big)_{AA}=\frac1N\sum_{j}e^{\,i\,\Omega_j\,n\varepsilon}=\begin{cases}(-1)^{m}&n=mN\\0&\text{other whole }n\end{cases}
```

**Step 2, the geometric series,** at any time τ in place of nε:

```latex
\frac1N\sum_{j}e^{\,i\,\Omega_j\tau}=\frac1N\,\frac{\sin(\pi\tau/\varepsilon)}{\sin(\pi\tau/P)}
```

**Step 3, kernel plus images.** Exactly:

```latex
\frac1N\,\frac{\sin(\pi\tau/\varepsilon)}{\sin(\pi\tau/P)}=\sum_{l}(-1)^{l}\;\frac{\varepsilon}{\pi}\,\frac{\sin\big(\pi(\tau-lP)/\varepsilon\big)}{\tau-lP}
```

The term l = 0 is the kernel of the integral. The others are its copies one period apart. For the whole line they go away as the period grows. Here the period is the round trip and they stay.

**Step 4, the limit** ε to 0 with P fixed. Each piece, divided by ε, becomes a spike of area 1:

```latex
\operatorname{Tr}U(\tau)\ \to\ P\sum_{l}(-1)^{l}\,\delta(\tau-lP)
```

**The energy by returns** has the same value at every ε:

```latex
E=\frac1\pi\int_0^\infty\frac{\operatorname{Tr}U(\tau)}{\tau^{2}}\,d\tau=\frac{1}{\pi P}\sum_{l\ge1}\frac{(-1)^{l}}{l^{2}}=-\frac{\pi}{12P}=-\frac{\pi}{24L\varepsilon}
```

**The energy by patterns** is three terms, each growing like 1/ε² and proportional to the gap:

```latex
E=\frac{\pi P}{6\varepsilon^{2}}-\frac{\pi P}{4\varepsilon^{2}}+\Big[\frac{\pi P}{12\varepsilon^{2}}-\frac{\pi}{12P}\Big]
```

The middle one is minus half the sum of the sizes of the rates. In the continuous form only that term is written, and it has no value alone. Written as integral plus images, the images are (−1)^l/(2πP·l²) in both forms, and the integral is zero with the tick kept and infinite without. So in the continuous case Euler–Maclaurin and zeta do one thing: they drop the integral, which is the gap with no walls, and keep the images, which are the round trips.

## 11. Across the gap, step by step: the sum up to L, the force, and zeta

**One step of the walk's own clock.** With the keep-going factor removed and the weight e^(−st) in t, one step dx is 1 + M·dx:

```latex
M=\begin{pmatrix}-s&a\\a&s\end{pmatrix},\qquad\big(1+M\,dx\big)^{L}=\sum_{j}\binom{L}{j}\big(M\,dx\big)^{j}\ \xrightarrow{\ dx\to0,\ L\,dx=d\ }\ e^{dM}
```

L steps is row L of Pascal's triangle. A number of steps that is not whole is the same series for any L, which is Newton's formula. Small steps give the exponential. This is E = 1 + Δ = e^D of Part 1, section C, on the walk.

**The sum up to L.** Call g(k) the count from wall to wall for a gap of k steps; with no flips, g(k) = e^(−sk) + e^(+sk). Build the gap one step at a time:

```latex
\ln g(L)=\ln g(0)+\sum_{k=1}^{L}f(k),\qquad f(k)=\ln g(k)-\ln g(k-1)\ \to\ s
```

f(k) is the growth of the count in the k-th step, and it settles to s. Taking the settled value out of each term leaves the part of section 7 that has not settled:

```latex
\sum_{k=1}^{L}\big[f(k)-s\big]=\ln\big(1+e^{-2sL}\big)-\ln2
```

**L not whole.** The terms h(k) = f(k) − s tend to zero, so the sum formula applies in its simplest form: go to infinity, and come back shifted by L.

```latex
\sum_{k=1}^{L}h(k)=\sum_{k\ge1}\big[h(k)-h(k+L)\big]
```

**The force is the last term.** Moving the wall out by one step adds one term. With small steps the term is a derivative:

```latex
F=-\frac{dE}{dL}=\frac1\pi\int_0^\infty\Big[\frac{\partial\ln g}{\partial L}-s\Big]ds=-\frac2\pi\int_0^\infty\frac{s}{e^{2sL}+1}\,ds=-\frac{\pi}{24L^{2}}
```

The force is carried by the share of the count that is still in the shrinking counter at the wall. For a wall with a gap on each side the settled value s is the same on both sides and drops out.

**Where the integral over s comes from.** It is an identity for one rate, not something put in:

```latex
\Omega=\frac2\pi\int_0^\infty\frac{\Omega^{2}}{\Omega^{2}+s^{2}}\,ds,\qquad\frac{\Omega^{2}}{\Omega^{2}+s^{2}}=1-\frac s2\,\frac{d}{ds}\ln\big(s^{2}+\Omega^{2}\big),\qquad\prod_{j}\Big(1+\frac{s^{2}}{\Omega_j^{2}}\Big)=\cosh(sL)
```

Added over the patterns, the logarithms become the logarithm of the count from wall to wall. Its part e^(sL) is the settled part. The rest, after one integration by parts, is the integral of section 8.

**Zeta as the Taylor coefficients of the sum up to L.** For light the part not settled is ln(1 − e^(−2sL)). Its change with L, with y = 2sL:

```latex
\frac{2s}{e^{2sL}-1}=\frac1L\Big[1-\frac y2-\sum_{m\ge1}\zeta(-m)\,\frac{y^{m+1}}{m!}\Big]=\frac1L-s+\frac{s^{2}L}{3}-\dots
```

The coefficient of the first power of the gap is −4ζ(−1)s². This is Part 1's definition of zeta (section G): the sum up to some number, with zeta as its Taylor coefficients. And it is Part 1's operator D/Δ (section F), with D = 2sL, the logarithm of one round trip's weight, and Δ = e^(2sL) − 1.

| Expand 1/(e^(2sL) − 1) in | You get | In the walk |
| --- | --- | --- |
| powers of e^(−2sL) | e^(−2sL) + e^(−4sL) + … | the round trips |
| powers of L | the Bernoulli numbers, which are ζ(−m) | the sum up to L as a series in the gap |

For the walker the function is 1/(e^y + 1) = 1/2 − y/4 + y³/48 − …, with the coefficients (1 − 2^(n+1))·ζ(−n). The series in L holds only while 2sL is below 2π (π for the walker), so it cannot be added over all s term by term. The energy needs the round trips.

**The two sides of zeta.** The round trips give ζ(2). The ladder of patterns, and the series in the gap, give ζ(−1). They are tied by zeta's own symmetry, at this one point:

```latex
\zeta(-1)=-\frac{\zeta(2)}{2\pi^{2}},\qquad\text{and in three dimensions}\qquad\zeta(-3)=\frac{3\,\zeta(4)}{4\pi^{4}}
```

## Part 3. Flips in the gap, three dimensions, real plates

*Sections 12 and 13 are in short. Their derivations are in "Diffusion and Telegraph" VI.8a and in the note of 20 November 2026. Section 14 is in full.*

## 12. A flip rate in the gap

With a flip rate a in the gap, the walker's own clock crosses it with section 11's M:

```latex
M=\begin{pmatrix}-s&a\\a&s\end{pmatrix},\qquad M\,M=\kappa^{2}\begin{pmatrix}1&0\\0&1\end{pmatrix},\qquad\kappa=\sqrt{s^{2}+a^{2}}
```

**From wall to wall**, with the walker's two wall conditions of section 2:

```latex
\begin{pmatrix}1&1\end{pmatrix}e^{LM}\begin{pmatrix}1\\1\end{pmatrix}=\underbrace{e^{\kappa L}}_{\text{settled}}\cdot\underbrace{\frac{\kappa+a}{\kappa}}_{\text{the walls alone}}\cdot\underbrace{\Big[1+\frac{\kappa-a}{\kappa+a}\,e^{-2\kappa L}\Big]}_{\text{not settled}}
```

**The patterns that fit** are where this vanishes at a turn. A pattern that winds along the gap with the number q turns at the rate √(q² + a²), and

```latex
q\,\cot(qL)=-a
```

**The energy** is the part not settled, as in section 8:

```latex
E=-\frac1\pi\int_0^\infty\ln\Big[1+\frac{\kappa-a}{\kappa+a}\,e^{-2\kappa L}\Big]\,ds
```

| In one round trip | No flips | Flips at the rate a |
| --- | --- | --- |
| the two walls give | −1 | −(κ − a)/(κ + a) |
| the two crossings give | e^(−2sL) | e^(−2κL), with κ at least a |

**Where the corners are.** The walker's time across the gap is now spread: its distribution is the kernel of "Diffusion and Telegraph" III.14, the walker that never flips and the Bessel terms. The count e^(LM) is that kernel with the weight e^(−st). Added over s, the crossings of m round trips give a Bessel function:

```latex
\int_0^\infty e^{-2m\kappa L}\,ds=a\,K_1(2maL)\ \xrightarrow{\ a\to0\ }\ \frac{1}{2mL}
```

So the Bessel function carries the corners of a closed walk, and the sum over m its round trips. With no corners only the 1/m² of section 9 is left.

| aL | E times L |
| --- | --- |
| 0 | −π/24 = −0.130900 |
| 0.5 | −0.01905422 |
| 1.3 | −0.00243490 |
| 2 | −0.00048035 |

The condition on q is equation (12) of [Saghian and co-authors (2012)](https://ar5iv.arxiv.org/html/1204.3181). The last three numbers agree to 8 digits with equation (4.21) of [Sundberg and Jaffe (2003)](https://ar5iv.arxiv.org/html/hep-th/0308010).

For a walker with the electron's flip rate, c/a is 3.9×10⁻¹³ m. At L = 10⁻¹² m the energy is already a thousandth of its value with no flips, and beyond that it falls as e^(−2aL/c). So the long-range force needs a carrier that never flips. Light is one (section 2).

## 13. Three dimensions

The walker has eight counters, two sets of four ("Diffusion and Telegraph" IV.4, IV.5a). Between two plates a distance d apart, with no flips:

|  | One dimension | Three dimensions |
| --- | --- | --- |
| the wall | the flip T, certain | R = A\_z·T on each set of four: it reverses the motion across the plates and leaves the sideways motion |
| the round trip | −1 | −1 |
| the patterns | rates (j − 1/2)π/L | winding (j − 1/2)π/d across the plates, any winding sideways |
| m round trips weigh | 1/m² | 1/m⁴ |

```latex
R=A_z\,T=\begin{pmatrix}0&0&1&0\\0&0&0&-1\\1&0&0&0\\0&-1&0&0\end{pmatrix},\qquad R\,R=\begin{pmatrix}1&0&0&0\\0&1&0&0\\0&0&1&0\\0&0&0&1\end{pmatrix}
```

By round trips, and by patterns with the sum of cubes S(x) = x²(x + 1)²/4 in the place of x(x + 1)/2:

```latex
\frac{E}{\text{area}}=\frac{\hbar c}{4\pi^{2}d^{3}}\sum_{m\ge1}\frac{(-1)^{m}}{m^{4}}=\frac{\pi^{2}\hbar c}{3\,d^{3}}\Big[\zeta(-3)-S\big(-\tfrac12\big)\Big]=-\frac{7\pi^{2}}{2880}\,\frac{\hbar c}{d^{3}}
```

This is the published value for a massless fermion field between plates ([arXiv:hep-th/9905039](https://arxiv.org/abs/hep-th/9905039), equation (16)). The two signs of section 2 and of section 15 give four cases, for one counter, in units of π²/(1440 d³):

|  | Round trip +1 | Round trip −1 |
| --- | --- | --- |
| plus half the rate for each pattern | −1: light | +7/8 |
| minus half the rate for each pattern | +1 | −7/8: the walker |

Light has two such counters, −π²/(720 d³). The walker has four in its filled half.

## 14. Real plates

*The picture first.* Two plates of charged walkers face each other across a gap d. Nothing is shone in. Each plate's charge jiggles on its own: its walkers step between the patterns they fill and the patterns they do not. The field takes the jiggle across the gap. There it turns the other plate's walkers, which answer, and the answer comes back. Every round trip depends on d. The plates' own jiggling does not. The force is the part that depends on d.

Three things are derived below: what a plate sends back (from the force on its walkers), that only round trips cross the gap (an identity between determinants), and what the plates' own jiggling is (from the filled half). What is put in is the material and how its patterns are filled.

**Letters of this section.** s is the real weight of section 7, per unit of time; in this formula it is usually written ξ. k∥ is the winding sideways, along the plates. κ = √(k∥² + s²) is the rate at which the field falls across the gap. It stands where section 12's κ = √(s² + a²) stood, with the sideways winding in the place of the flip rate. d is the distance between the plates, as in section 13, and ℓ the thickness of a plate. r₁ and r₂ are what the two plates send back. a is the flip rate of the plates' walkers, so their mass is ħa/c². ϵ(s) is a plate's response to the field; it is not the tick of section 10. Units ħ = c = 1 unless written.

**(A) Open paths and closed paths.** Let u be what one crossing of the gap gives the field: a turn for a wave sent in (section 6), e^(−κd) at a real weight (section 7). A wave sent in from outside bounces any number of times and leaves. Each number of round trips counts once:

```latex
\sum_{m\ge0}\big(r_1r_2\,u^{2}\big)^{m}=\frac{1}{1-r_1r_2\,u^{2}}
```

This is the Airy sum of section 6. There u was the tag of one tick and the two walls gave −sin²θ. Here u is one whole crossing and the two plates give r₁r₂. The Casimir sum is the same bounces on paths that come back to where they started. A round trip wound m times is one closed path with m starting places, so it counts once in m, as in section 4:

```latex
\ln\big(1-r_1r_2\,e^{-2\kappa d}\big)=-\sum_{m\ge1}\frac1m\big(r_1r_2\,e^{-2\kappa d}\big)^{m}
```

The force is the plain bouncing sum of section 8. Moving a plate removes the 1/m:

```latex
-\frac{\partial}{\partial d}\ln\big(1-r_1r_2\,e^{-2\kappa d}\big)=-2\kappa\sum_{m\ge1}\big(r_1r_2\,e^{-2\kappa d}\big)^{m}=-\frac{2\kappa\,r_1r_2\,e^{-2\kappa d}}{1-r_1r_2\,e^{-2\kappa d}}
```

Each round trip carries the momentum 2κ across the gap. The patterns that fit are where 1 − r₁r₂u² = 0 with u a turn. Half their rates, added and carried to a real weight, is the logarithm (van Kampen, Nijboer and Schram 1968). With r₁r₂ = 1 and no sideways winding the factor is section 5's factor for light, 1 − e^(−2sL).

**(B) What the field's weight gives, in three lines.** "Diffusion and Telegraph" VI.2 (F) gives the field φ on the links the weight e^(−½ φ·Kφ). K is the free part K₀ plus the plates' part Λ. Three facts hold for any weight of this form. In them 1 is the table of K's size with 1 on the diagonal and 0 elsewhere:

```latex
\begin{aligned}
\langle\varphi\,\varphi\rangle&=K^{-1}\\[4pt]
\ln\det K&=\ln\det K_0+\operatorname{Tr}\ln\big(1+K_0^{-1}\Lambda\big)=\ln\det K_0-\sum_{m\ge1}\frac{(-1)^{m}}{m}\operatorname{Tr}\big(K_0^{-1}\Lambda\big)^{m}\\[4pt]
\partial_d\ln\det K&=\operatorname{Tr}\big(K^{-1}\,\partial_dK\big)
\end{aligned}
```

| Line | What it says |
| --- | --- |
| 1 | what the field does at two places, on average, is the kernel K⁻¹ |
| 2 | the determinant is the closed paths: free, plate, free, plate, counted once in m |
| 3 | ∂K/∂d is not zero only at the plate, so the force is the kernel read at the plate |

The smallest case is two surfaces a distance d apart, each with the penalty λᵢφ(zᵢ)²/2. The free kernel on the two surfaces at a fixed κ, and the determinant with the penalties:

```latex
K_0^{-1}\Big|_{\text{surfaces}}=\frac1{2\kappa}\begin{pmatrix}1&e^{-\kappa d}\\e^{-\kappa d}&1\end{pmatrix}
```

```latex
\det\Big[\begin{pmatrix}1&0\\0&1\end{pmatrix}+\frac1{2\kappa}\begin{pmatrix}1&e^{-\kappa d}\\e^{-\kappa d}&1\end{pmatrix}\begin{pmatrix}\lambda_1&0\\0&\lambda_2\end{pmatrix}\Big]=\Big(1+\frac{\lambda_1}{2\kappa}\Big)\Big(1+\frac{\lambda_2}{2\kappa}\Big)-\frac{\lambda_1\lambda_2\,e^{-2\kappa d}}{4\kappa^{2}}
```

Divide by the two factors of the surfaces taken alone:

```latex
1-\frac{\lambda_1}{2\kappa+\lambda_1}\,\frac{\lambda_2}{2\kappa+\lambda_2}\,e^{-2\kappa d}=1-r_1r_2\,e^{-2\kappa d},\qquad r_i=\frac{\lambda_i}{2\kappa+\lambda_i}
```

The gap enters only through round trips, and r is what one surface does to the field. For plates of walkers, (C) and (D) derive r, and (G) shows the same identity for the plates themselves.

**(C) The plate, as a material.** Take walkers of charge q, flip rate a and number density n₀, held in a slab. Heavy opposite charges keep the slab neutral and in its place. Two things are put in, and both are stated:

| Put in | What it is |
| --- | --- |
| the material | these three numbers; the walkers are slow, of positive energy and unpolarized; their response is taken local and without collisions |
| the state | the field has the weight of (B) with nothing sent in; zero temperature |

Nothing else is chosen. In particular no wall factor is. "Diffusion and Telegraph" VI.2 (D) gives the force on a walker in the field, dπ/dt = q(E + v × B). In a material at rest the term v × B is of second order. To first order, with the walkers' own conservation and the current j:

```latex
\frac{\hbar a}{c^{2}}\,\partial_t\mathbf v=q\,\mathbf E,\qquad\partial_t\delta n+n_0\nabla\cdot\mathbf v=0,\qquad\mathbf j=q\,n_0\mathbf v,\qquad\partial_t\mathbf j=\frac{n_0q^{2}c^{2}}{\hbar a}\,\mathbf E
```

Both signs of charge add, through q². Let 𝒫 be the polarization, with ∂𝒫/∂t = j. For a field that turns at the rate ω this gives −ω²𝒫 = ω\_p²E. At a real weight ω² becomes −s². That is the plate's answer to a field that has grown as e^(st): the plate answers only what has already arrived.

```latex
\epsilon(\omega)=1-\frac{\omega_p^{2}}{\omega^{2}},\qquad\epsilon(s)=1+\frac{\omega_p^{2}}{s^{2}},\qquad\omega_p^{2}=\frac{n_0q^{2}c^{2}}{\hbar a}
```

This is the plasma without collisions, got from the force on the plate's walkers. The units are those of "Diffusion and Telegraph"; in SI there is an ε₀ under q².

**(D) What a plate sends back, by matching.** Empty space is at z < 0 and the material at z > 0. Outside, the field falls at the rate κ. Inside it falls at the rate κ\_m:

```latex
\kappa=\sqrt{k_\parallel^{2}+s^{2}},\qquad\kappa_m=\sqrt{k_\parallel^{2}+\epsilon(s)\,s^{2}}=\sqrt{\kappa^{2}+\omega_p^{2}}
```

The arriving field is e^(−κz), the part sent back r·e^(κz), the part inside t·e^(−κ\_m z). The t here carries a subscript and is not a time. No sheet of charge or current is added at the surface.

*Electric field along the plates* (called TE). The field and its slope are the same on the two sides:

```latex
\begin{pmatrix}1&-1\\\kappa&\kappa_m\end{pmatrix}\begin{pmatrix}r_{\rm TE}\\t_{\rm TE}\end{pmatrix}=\begin{pmatrix}-1\\\kappa\end{pmatrix}\qquad\Longrightarrow\qquad r_{\rm TE}=\frac{\kappa-\kappa_m}{\kappa+\kappa_m}
```

*Magnetic field along the plates* (called TM). The field, and its slope divided by ϵ, are the same on the two sides:

```latex
\begin{pmatrix}1&-1\\\kappa&\kappa_m/\epsilon\end{pmatrix}\begin{pmatrix}r_{\rm TM}\\t_{\rm TM}\end{pmatrix}=\begin{pmatrix}-1\\\kappa\end{pmatrix}\qquad\Longrightarrow\qquad r_{\rm TM}=\frac{\epsilon\,\kappa-\kappa_m}{\epsilon\,\kappa+\kappa_m}
```

These are the wall rules that this material gives: a charge pushed by the arriving field, its current feeding Maxwell's equations, and the whole solution having a part that is sent back. No turn for each hit is put in. A plate of thickness ℓ with empty space on both sides sends back

```latex
r_{\rm plate}=\frac{r\,\big(1-e^{-2\kappa_m\ell}\big)}{1-r^{2}\,e^{-2\kappa_m\ell}},\qquad r=r_{\rm TE}\ \text{or}\ r_{\rm TM}
```

That is the first reflection, then the part that goes in, comes back from the far face, and makes any number of round trips inside: the Airy sum again, inside the plate. A thin plate lets the field through. For κ\_mℓ large the rule of the thick plate is back.

| Strong response, ω\_p large at a fixed s | r |
| --- | --- |
| electric field along the plates | −1 |
| magnetic field along the plates | +1 |

Two equal plates then have r₁r₂ = +1 in each of the two. That is the mirror of section 2, with its round trip +1, reached from a strong response.

**(E) The round trips, and the force.** Put these r where the penalties stood in (B). Removing the sizes of the field in the gap leaves, for each of the two polarizations,

```latex
\det\begin{pmatrix}1&-r_1e^{-\kappa d}\\-r_2e^{-\kappa d}&1\end{pmatrix}=1-r_1r_2\,e^{-2\kappa d}
```

This is section 4's determinant for light, 1 − u^(2L), with the plates' r in it. The energy for each unit of area, and the force with the material held fixed, are

```latex
\begin{aligned}
\frac{E}{\text{area}}&=\frac{\hbar}{2\pi}\int_0^\infty ds\int\frac{d^{2}k_\parallel}{(2\pi)^{2}}\sum_{\text{2 polarizations}}\ln\big(1-r_1r_2\,e^{-2\kappa d}\big)\\[6pt]
\frac{F}{\text{area}}&=-\frac{\hbar}{\pi}\int_0^\infty ds\int\frac{d^{2}k_\parallel}{(2\pi)^{2}}\;\kappa\sum_{\text{2 polarizations}}\frac{r_1r_2\,e^{-2\kappa d}}{1-r_1r_2\,e^{-2\kappa d}}
\end{aligned}
```

This is Lifshitz's formula, with r fixed by the plates' walkers.

| Section 8, light between two mirrors | Here |
| --- | --- |
| +(1/2π)∫ln(1 − e^(−2sL))ds | the same 1/2π and the same integral over s |
| nothing in front of the exponential | r₁r₂ in front of it |
| s in the exponent | κ in the exponent |
| one direction | added over the sideways windings and the two polarizations |

The 1/2π with the integral over s is half a frequency for each mode, by the identity of section 11. Two equal plates have r₁r₂ = r², which is not negative: they attract. The field and the plates' own patterns are counted together in this one expression. An energy of surface patterns added afterwards would count the same patterns twice. (Reflections used in the determinant: Rahi, Emig, Graham, Jaffe and Kardar, *Phys. Rev. D* 80, 085021 (2009). The thin plasma sheet and its surface patterns: Bordag, *J. Phys. A* 39, 6173 (2006).)

**(F) The ideal force comes out.** Take two equal thick plates. Let y = 2κd, which is section 11's y with κ in the place of s, and μ = s/κ, between 0 and 1:

```latex
\begin{aligned}
\frac{E\,d^{3}}{\text{area}\;\hbar c}&=\frac{1}{32\pi^{2}}\int_0^\infty dy\,y^{2}\int_0^1d\mu\sum_{\text{2 polarizations}}\ln\big(1-r^{2}e^{-y}\big)\\[6pt]
\frac{F\,d^{4}}{\text{area}\;\hbar c}&=-\frac{1}{32\pi^{2}}\int_0^\infty dy\,y^{3}\int_0^1d\mu\sum_{\text{2 polarizations}}\frac{r^{2}}{e^{y}-r^{2}}
\end{aligned}
```

With r² = 1 the function under the second integral is section 11's 1/(e^y − 1). The two lines then give −π²/720 and −π²/240: light's value in section 13, and the ideal pressure −π²ħc/240d⁴. With the r of (D):

| ω\_p d/c | F / F ideal |
| --- | --- |
| 0.1 | 0.0188044 |
| 1 | 0.1538280 |
| 5 | 0.4655710 |
| 10 | 0.6396879 |
| 50 | 0.9022738 |
| 200 | 0.9739226 |

Gauss–Legendre on both axes, with 240 and with 360 nodes, agree to the digits shown. This is the integral with the plate's response, and how it comes to the ideal value. It is not a run of plates made of walkers. (G) is that run.

**(G) From the plates' own walkers.** (C) to (F) take the plate's response as the plasma of (C), and the field's jiggling from the weight of (B). The walk can do without the second. The jiggling is the plates' own, and the filled half makes it what a vacuum needs. There are two runs. Both are on the walk with one direction along the plates and one across. (In one space dimension a neutral plate has no field outside it, by Gauss's law, so two such plates do not feel each other.) On this walk the field's static kernel at the sideways winding k∥ is e^(−κ|z − z′|)/(2 sinh κ), with cosh κ = 2 − cos k∥.

*The plate is not a lamp.* Take one slab where the flip rate is smaller, so that walkers are held in it. Fill every pattern below a level E\_F: the filled half, and a band of walkers held in the slab. Read the plate's charge at one site. The charge jiggles by lines. A line goes from a filled pattern o to an empty pattern e. Its rate Ω is the rate of e less the rate of o. Its weight W(z, z′) is the product of the overlaps of the two patterns at the sites z and z′. The plate's response χ at a real weight, and the jiggling C, are then

```latex
\chi(s;z,z')\Big|_{\text{symmetric part}}=-\sum_{\text{lines}}W(z,z')\,\frac{\Omega}{s^{2}+\Omega^{2}},\qquad C(z,z')=\frac12\sum_{\text{lines}}W(z,z')
```

```latex
\frac2\pi\int_0^\infty\frac{\Omega}{s^{2}+\Omega^{2}}\,ds=\begin{cases}+1&\text{a line that goes up, }\Omega>0\\-1&\text{a line that goes down}\end{cases}\qquad\Longrightarrow\qquad C=-\frac1\pi\int_0^\infty\chi\Big|_{\text{symmetric part}}\,ds\quad\text{when every line goes up}
```

The integral is section 11's identity for one rate, divided by the rate. With the half filled every line goes up, and the run gives the last equality to 7×10⁻⁹. This is "half a frequency for each of the plate's lines", with no half frequency of the field used.

| The plate | Its lines | What it is |
| --- | --- | --- |
| one walker of the band alone, the lower half empty | 93% of the weight goes down, at Ω near −2a | a lamp: the walker drops into the empty lower patterns |
| the lower half filled | none goes down | not a lamp |
| one walker lifted | one goes down | a lamp again |
| hot, at the temperature Θ | (up + down)/(up − down) = coth(Ω/2Θ), on 29,765 lines to 10⁻¹⁴ | Planck's count |

The second row is exchange. The lower patterns are taken, and the lone walker's downward weight is cancelled exactly, line by line, by the exchange weights of the walkers below it. So "not a lamp" is "no walker can step down", which is "the lowest patterns are filled". That is the state put in at (C), in the walk's words.

*Two plates, near field.* Take two such slabs, centre to centre d, joined by the field's static kernel v(z, z′) = q²e^(−κ|z − z′|)/(2 sinh κ). The static kernel is the near field. It is good while g·d is small, where g = q² times half the plate's Drude weight, and the Drude weight is 2v\_F/π from the walkers' own band. In the chain below 1 is the table over the sites with 1 on the diagonal, and χ\_s is one plate's response with its own screening:

```latex
\begin{aligned}
\chi_s&=\chi\,(1-v\chi)^{-1}\\[4pt]
r_R&=\frac{q^{2}}{2\sinh\kappa}\sum_{z,z'}e^{\kappa(z-z_c)}\,\chi_s(z,z')\,e^{\kappa(z'-z_c)}\\[4pt]
\frac{\det(1-v\chi)_{\rm both}}{\det(1-v\chi)_1\,\det(1-v\chi)_2}&=1-r_R\,r_L\,e^{-2\kappa d}\\[4pt]
E(d)&=\int\frac{dk_\parallel}{2\pi}\,\frac1{2\pi}\int_0^\infty ds\,\ln\big(1-r_R\,r_L\,e^{-2\kappa d}\big)\\[4pt]
F&=-\frac{dE}{dd}=-\Big\langle\frac{\partial V_{12}}{\partial d}\Big\rangle=\int\frac{dk_\parallel}{2\pi}\sum_{z_1,z_2}\kappa\,v(z_1,z_2)\,C_{12}(z_1,z_2)
\end{aligned}
```

| Line | What it says | In the run |
| --- | --- | --- |
| 1 | one plate, with its own screening |  |
| 2 | what it sends back when e^(κz) arrives; r\_L is the same with e^(−κ(z − z\_c)), z\_c the plate's centre |  |
| 3 | only round trips cross the gap: (B)'s identity, for the plates themselves | to 10⁻¹³ at every k∥, s and d |
| 4 | (E)'s energy, in this smaller space |  |
| 5 | the force two ways: from the energy, and as the pull between the two plates' charges, V₁₂ being their energy through v | equal to 10⁻¹⁶ |

C₁₂ is how the two plates' charges move together because of the gap. It is negative, since opposite charges face each other. It falls as e^(−κd), one crossing. The force at each k∥ falls as e^(−2κd), a round trip, and the first round trip carries 86 to 87% of it.

| Compared with Lifshitz's near-field formula | d = 24 sites | Far apart |
| --- | --- | --- |
| the material read off the walkers: their density across the slab, v\_F and the Drude weight; nothing fitted | within 1.3% | within 0.04% from d = 96 |
| the same material as a sheet of no thickness | off by 9% | off by 2% at d = 172 |
| the plasma of (C) | 0.52 of the force | 0.88 at d = 172 |

The plasma of (C) leaves out the walkers' own motion, and is reached only as v\_F²/(g·d) goes to 0. The lines of the filled half itself were left out. They are the vacuum's polarization: a dielectric constant of 1 + 4×10⁻³ at this charge, which moves the force by under 1%.

So in the near field the whole force is the plates' own upward lines, carried across the gap and back. The field's own jiggling, which is there with no walkers at all, was not used. This is the source-theory route to the Casimir force (Schwinger, DeRaad and Milton, *Ann. Phys.* 115, 1 (1978)), in the walk's words.

**(H) What is put in, and what is open.**

|  |  |
| --- | --- |
| put in | the material and the state of (C); in (G) the state is "every pattern below E\_F is filled" |
| derived | what a plate sends back (D); that only round trips cross the gap (B), (E), and exactly on the lattice (G); the force two ways (G); the plates' jiggling as their response (G) |
| open: the far field | (G) uses the field static. Lifshitz's κ = √(k∥² + s²/c²) needs the moving rule between the plates' walkers. Whether the time-symmetric kernel gives it, or needs the absorber condition to act as retarded, is not decided here |
| open: three dimensions | the runs of (G) have one direction along the plates; three space dimensions with two polarizations are not run |
| open: a real metal | collisions, binding and the structure of the surface |

Checks: `scripts/casimir_doc/check_plates_section.py` for (A) to (F) as written here and the identity of (G), 9 checks; `scripts/plates_from_charged_walkers_checks.py` and `scripts/interaction_and_plates_checks.py` 5 for the earlier form of (B) to (F); `scripts/plate_of_walkers_sum_and_difference.py` and `scripts/two_walker_plates_casimir_2plus1.py` for the two runs of (G). All were run again on 29 November 2026 and pass.

## 15. What is put in, and what is not shown

**Put in.** Everything in sections 1 to 7 is one walker, or one wave, between two walls. Two things in sections 8 and 9 are not (the third was listed here by mistake):

1. **For light: half a frequency for each mode.** This is the +1/2π in front of light's energy.
2. **For the walker: each pattern once, with minus its rate.** This is the −1/π.
3. **The adding over the real weights s**, with ds/π. This is not put in. It is the identity for one rate in section 11. "Diffusion and Telegraph" VI.8a (10) reads the same integral as a count of weights over a long time, which is a reading of it.

**Can the walker's factor be got from light's?** Not from the half itself. Both come from one demand, applied to the two signs of the round trip. Let each pattern give p times its rate (this p is not Part 1's number of correction terms). The number of ways N walkers go round the gap, for the two weights s and −s, is then:

| Round trip | p | Count | Weights of N = 0, 1, 2, … | A count? |
| --- | --- | --- | --- | --- |
| +1, light | +1/2 | 1/(1 − e^(−2sL)) | 1, 1, 1, 1, … | yes |
| −1, walker | +1/2 | 1/(1 + e^(−2sL)) | 1, −1, 1, −1, … | no |
| −1, walker | −1 | (1 + e^(−2sL))² | 1, 2, 1 | yes |
| +1, light | −1 | (1 − e^(−2sL))² | 1, −2, 1 | no |

The weights are in powers of e^(−2sL). The demand is that no weight be negative. With light's round trip that leaves the half, with any number in a pattern. With the walker's round trip it leaves "once", with one at most in a pattern. So given the demand, the sign of section 2 decides the factor. The demand itself is not derived (VI.5a, VI.8a).

**Not shown.**

1. **Two readings of the energy with the tick kept.** "Diffusion and Telegraph" VI.4 (8) and III.15g give each turn angle the weight minus the angle. Section 9 gives it w. They agree for a small tick. With the tick kept, minus the angle has a second corner at ϑ = π and gives no term for the gap. On a ring with a wall that is moved, minus the angle gives no force and w gives one (two\_readings\_of\_the\_energy\_tick\_kept.py). This document uses w. "Diffusion and Telegraph" has not been changed to match.
2. **Flips in the gap.** Section 12 gives the result in short. The step from the patterns to the count from wall to wall is checked there on 200,000 patterns and not proved. With the tick kept the angles are then not equally spaced, and the Euler–Maclaurin step of section 9 does not apply as it stands.
3. **Three dimensions.** The walker between plates exists as a sum over closed paths, −7π²/(2880 d³) per unit area. Section 13 gives it in short. It is not redone here from a table, and three dimensions with a flip rate is not done.
4. **Real plates.** The force that is measured is light between plates made of walkers. Section 14 derives it for plates that are a plasma of walkers, and in the near field from the plates' own walkers. The far field, three dimensions with two polarizations, and a real metal are open (section 14 (H)).
5. **Other values of x.** Only x = −1/2 and x = 0 come from the walls of section 2.
6. **Light as a pair of counters.** Light obeys the lines of the walk with no flip rate, but it is acted on from both sides and the walker from one (IV.5e (D)). Section 2 uses light's pair as IV.5g writes it.

**Open in Part 1.** A bound on what is left over at a finite n in the Bernoulli form, and moving the limit inside the sum over r in section D for a general f. For powers both are settled by the proof post of Lines That Connect. The journal references of Müller and Schleicher are not confirmed; only the arXiv paper was read.

## 16. Checks and sources

| Script, in `scripts/casimir_doc/` | Covers | Result |
| --- | --- | --- |
| `check_draft_2.py` | sections 3 to 5, 8 and 9: the walker followed tick by tick, the table as printed, the determinants, wall to wall, the weight w, both energies by returns and by angles, both forces | 7 checks, all pass |
| `energy_from_the_tick_table.py` | the energy with the tick kept at L = 3, 12, 40; a ring with two wall sites; flips in the gap against the integral | 9 checks, all pass |
| `euler_maclaurin_on_the_turn_angles.py` | section 9, the midpoint rule and the moved points | 4 checks, all pass |
| `from_the_walk_equation_to_the_gap.py` | sections 1, 5, 7 and the three walls of section 8 | 8 checks, all pass |

Sections 10 and 11, all in the same folder and all passing: `limits_of_the_tick_kept_expressions.py` (the four steps and both energies at three ticks), `own_clock_steps_pascal_and_sum_up_to_L.py` (Pascal's row, Newton's series, the sum up to L and its extension to L not whole, with and without flips), `zeta_as_taylor_coefficients_in_the_gap.py` (the series in the gap and where it stops holding). The derivation of 12 November is the user's own, with the step from its third line to its fourth completed by the images.

The Airy sum of section 6 was checked on 22 November (`scripts/note_2026_11_20/airy_sum_amplitudes_or_counts.py`, `airy_formula_is_the_modes.py`); those two were not rerun for this document.

| Source | Used for |
| --- | --- |
| [Diffusion and Telegraph](https://claude.ai/artifact/LsaSDJNQZgNNm4YgURFY5b) III.1, III.2, III.5a, III.15a | section 1 |
| the same, IV.5f, IV.5g | light's pair and light's wall |
| the same, III.15d | the real weight |
| the same, VI.5a, VI.8, VI.8a | the share that has not settled; the table of section 10 |
| "Side results of the walk", items 1 and 2 | the tag on each tick |

Part 1 is the sum formula of the earlier version of this document, rewritten, with its letters changed where they met the walk's, and without the section on decaying exponentials and the accuracy table. Its sources are the two videos of Lines That Connect, [How to Extend the Sum of Any\* Function](https://www.youtube.com/watch?v=hkn9zeRuzHs) and [Extending the Zeta Function with Fractional Sums](https://www.youtube.com/watch?v=N0Ho0XGuXZs), their [proof post](https://linesthatconnect.github.io/blog/proof-of-the-fractional-sum-definition-of-the-zeta-function), and Müller and Schleicher, [arXiv:math/0502109](https://arxiv.org/abs/math/0502109). It was checked on 28 November (`check_opening_sections_draft.py`, 11 checks). Sections 12 and 13 were checked with `check_redo_draft.py`, section 14 with the scripts named at its end, and the two sentences on one walker alone (section 8) and on the electron's flip rate (section 12) with `check_two_added_sentences.py`.

This document replaces the version of 21 November 2026, which is in this document's version history. Sections 4, 8, 9 and 10 here do the work of its sections on closed worldlines, the coin's version, and modes and loops, written from the walk's table. Its section on loops that miss closing is carried over only as far as the moved points of section 9. Its section on the plates is section 14.
