# Quadratic heuristics

Two methods of {func}`~assignite.qap` look for a good solution quickly: FAQ
(`"faq"`) and the alternating algorithm (`"aa"`). Both reduce a quadratic problem to
a sequence of linear ones. A local search over swaps then improves the result of the
alternating algorithm, and prepares the starting solution of branch and bound. One
matrix, the gradient, drives all three. Most of the optimizations on this page are
about computing it less often or with less work.

## Where the speed comes from

SciPy and assignite run the same FAQ algorithm. The table starts with SciPy and adds
one technique at a time, so each row includes everything above it. It shows complete
calls with 1000 nodes and 30 iterations, in milliseconds.

| FAQ | Uniform | Layout |
|---|---|---|
| SciPy | 3,100 | 8,300 |
| Same steps, with `lap` for the assignment problems | 1,030 | 1,200 |
| + One gradient per iteration | 450 | 540 |
| + Low-rank updates | 320 | 480 |
| + Warm starts | 200 | 370 |
| + First step by sorting | 210 | 200 |

"Uniform" has independent uniform weights in both matrices. "Layout" has sparse
flows in $A$ and distances on a grid in $B$.

- **[`lap`](linear_assignment.md)** solves the assignment problem of each iteration.
  The gradients of a layout problem have a lot of structure, which takes SciPy's
  solver much longer.
- **[One gradient per iteration](#faq-gradient)** is enough, because the others follow
  from it. The textbook version computes six matrix products per iteration for the
  gradient and the step size.
- **[Low-rank updates](#qap-gradient)** adjust a matrix product instead of computing it
  again, if only some nodes have moved.
- **[Warm starts](#faq-warm-starts)** begin each assignment problem with the prices of
  the previous one.
- **[Sorting](#faq-first-step)** replaces the first assignment problem. On the layout
  problem, `lap` would need 170 ms for it, and sorting takes 1 ms.

The alternating algorithm uses the same techniques. Without the local search, the
same two problems take:

| Alternating algorithm | Uniform | Layout |
|---|---|---|
| Full products, no warm starts | 590 | 1,150 |
| + Low-rank updates | 340 | 810 |
| + Warm starts | 140 | 220 |

The [local search](#qap-local-search) adds 250 and 370 ms. It gets the gains of all
swaps from the gradient. For 1000 nodes, that takes 12 ms instead of 1.1 s.

(qap-notation)=
## Notation

A permutation $p$ is written as a matrix $P$ with $P_{i\,p(i)} = 1$ and
zeros elsewhere. The *positions* $i$ are the nodes of $A$, the *values*
$p(i)$ are the nodes of $B$. With $\langle X, Y \rangle = \sum_{ij} X_{ij}
Y_{ij}$, all solvers minimize

$$
f(P) = \langle A, P B P^T \rangle + \langle L, P \rangle .
$$

The matrix $L$ holds the interactions with the fixed pairs of
`partial_match`. It is absent if there are none. Maximization negates $B$
and $L$, so the rest of the code only ever minimizes.

The gradient of $f$ is

$$
G(P) = A P B^T + A^T P B + L .
$$

The entry $G_{iv}$ is the first-order cost of putting value $v$ at position
$i$ while everything else stays in place.

(qap-gradient)=
## The gradient at a permutation

For a general $P$ the gradient takes four matrix products. For a permutation
matrix $Q$ it takes two, because multiplying by $Q$ only reorders rows. The
product $A Q B^T$ is `A @ B.T[q]`. If $A$ and $B$ are both symmetric, the
two terms are equal and one product is enough.

Successive permutations also resemble each other. If only $k$ entries
differ, then only $k$ rows of `B.T[q]` differ, and the change of the product
has rank $k$. It costs $O(k n^2)$ instead of $O(n^3)$. The code takes this
route when at most half of the entries changed:

```{literalinclude} ../../assignite/_qap.py
:language: python
:pyobject: _VertexGradient.update
:dedent: 4
```

NumPy passes the products to BLAS, which is hard to beat for dense matrices.

## FAQ

FAQ (Vogelstein et al., 2015) lets $P$ be any doubly stochastic matrix, a
matrix with non-negative entries whose rows and columns sum to one. It then
runs the Frank-Wolfe method. Each iteration

1. finds the permutation $Q$ that minimizes $\langle G(P), Q \rangle$, a
   linear assignment problem,
2. finds the best point on the line between $P$ and $Q$,
3. moves $P$ there.

At the end, another linear assignment problem turns $P$ into a permutation.

(faq-gradient)=
### One gradient per iteration

$P$ is dense, so computing $G(P)$ directly takes four full products. From the
second iteration on this is never necessary. The new point is $\alpha P +
(1 - \alpha) Q$, and since $G$ is linear up to a constant,

$$
G(\alpha P + (1 - \alpha) Q) = \alpha\, G(P) + (1 - \alpha)\, G(Q) .
$$

The gradient at $P$ is already known from the previous iteration. Only the
gradient at the permutation $Q$ is new, and the previous section shows how
to get it cheaply.

The two gradients also give the exact line search. With $R = P - Q$,

$$
\begin{aligned}
f(Q + \alpha R) &= f(Q) + b \alpha + a \alpha^2, \\
a &= \tfrac{1}{2} \langle R, G(P) - G(Q) \rangle, \\
b &= \langle R, G(Q) \rangle .
\end{aligned}
$$

The minimum over $0 \le \alpha \le 1$ is at $-b / 2a$ if the parabola opens
upwards and this point lies in range. Otherwise it is at one of the ends.
The kernel `faq_step` computes the inner products in one pass over the
matrices and updates $P$ and the gradient in a second one.

(faq-first-step)=
### The first step is a sort

By default, FAQ starts from the barycenter, where every entry of $P$ is
$1/n$. The gradient there depends only on row and column sums. If $r_A, c_A$
are the row and column sums of $A$, and $r_B, c_B$ those of $B$,

$$
G = \tfrac{1}{n} \left( r_A r_B^T + c_A c_B^T \right) .
$$

If $A$ is symmetric, then $r_A = c_A$ and this is a single outer product
$x y^T$ with $x = r_A$ and $y = (r_B + c_B) / n$. The same works for a
symmetric $B$. Minimizing $\sum_i x_i y_{q(i)}$ needs no assignment solver.
By the rearrangement inequality, the largest $x$ goes with the smallest $y$,
the second largest with the second smallest, and so on. Two sorts replace
the first linear assignment problem, from 64 nodes on and without fixed
pairs. The sorted order also yields column prices, which give the second
problem a warm start.

(faq-warm-starts)=
### Warm starts

The gradient changes less from one iteration to the next as FAQ converges.
Each linear assignment problem therefore starts from the prices and the
assignment of the previous one. The page on the linear solver
[explains how that works](#lap-warm-starts).

### The last step

If the last line search ends at $\alpha = 0$, then $P$ equals the
permutation $Q$ and the final assignment problem is skipped.

### Where the time goes

The table shows what remains to be done, for the default 30 iterations on the two
problems from above.

| Problem | Total | Gradient | Assignment problems | Line search and update | Full products | Low-rank updates |
|---|---|---|---|---|---|---|
| Uniform | 209 ms | 67% | 19% | 9% | 7 | 23 |
| Layout | 210 ms | 62% | 24% | 9% | 21 | 9 |

On the uniform problem, all 1000 entries of $Q$ change in each of the first
two updates. In the last three iterations fewer than 100 do. On the layout
problem $Q$ keeps changing in many places, so most products are full ones.

## The alternating algorithm

This method splits the two occurrences of the permutation into $s$ and $t$:

$$
g(s, t) = \sum_{ij} A_{ij} B_{s(i)\,t(j)}
+ \tfrac{1}{2} \sum_i \left( L_{i\,s(i)} + L_{i\,t(i)} \right) .
$$

For $s = t$ this is the original objective. If one of the two is fixed, the
other is the solution of a linear assignment problem. The cost of
$s(i) = u$ for a given $t$ is entry $(i, u)$ of `A @ B.T[t] + L / 2`, and
similarly for $t$. The algorithm alternates between the two sides until $g$
stops falling. It cannot rise, because each step finds an exact minimum.

The same techniques as in FAQ apply. The cost matrices are products with a
permutation, so they are updated by low-rank products when few entries
change. Each side has its own sequence of warm-started assignment problems.
The first permutation comes from the barycenter and is found by sorting
when possible.

In the end $s$ and $t$ can differ. The one with the smaller objective wins
and goes to the local search.

(qap-local-search)=
## Local search

The search exchanges the values of two positions, always picks the swap
that lowers the objective the most, and stops when no swap helps. A
straightforward implementation computes the effect of each of the $n(n-1)/2$
swaps in $O(n)$, which makes the first step an $O(n^3)$ scalar loop.

### Gains from the gradient

Suppose positions $i$ and $j$ hold $u = p(i)$ and $v = p(j)$ and exchange
them. The permutation matrix changes by $D = (e_i - e_j)(e_v - e_u)^T$,
where $e_k$ is the $k$-th unit vector. The objective is quadratic, so

$$
f(P + D) - f(P) = \langle G(P), D \rangle + \langle A, D B D^T \rangle .
$$

$D$ has only four non-zero entries and rank one, and both terms collapse:

$$
\begin{aligned}
\delta_{ij} = {} & G_{iv} - G_{iu} + G_{ju} - G_{jv} \\
& + (A_{ii} + A_{jj} - A_{ij} - A_{ji}) (B_{uu} + B_{vv} - B_{uv} - B_{vu}) .
\end{aligned}
$$

Given the gradient, every swap costs $O(1)$. The expensive part has moved
into the gradient, and that is a matrix product again.

### Updating after a swap

After positions $r$ and $s$ exchange their values, all other $\delta_{ij}$
change too. The change of the gradient has rank two, and inserting it into
the formula gives an update due to Taillard (1991). For $i, j \notin
\{r, s\}$,

$$
\delta_{ij} \leftarrow \delta_{ij} + (x_i - x_j)(y_i - y_j) + (z_i - z_j)(w_i - w_j)
$$

with, for the permutation $p$ after the swap,

$$
\begin{aligned}
x_k &= A_{rk} - A_{sk}, & y_k &= B_{p(s)\,p(k)} - B_{p(r)\,p(k)}, \\
z_k &= A_{kr} - A_{ks}, & w_k &= B_{p(k)\,p(s)} - B_{p(k)\,p(r)} .
\end{aligned}
$$

If both matrices are symmetric, the two products are equal and only one is
computed. The pairs that involve $r$ or $s$ follow from the gain formula. It
needs row $r$ and column $p(r)$ of the current gradient, and the same for
$s$. The solver keeps the gradient of the last matrix product and adds the
rank-two changes of all swaps since. That costs $O(n)$ for each of these
swaps, so the work grows with their number. After 64 swaps, Python computes
a fresh gradient, by a low-rank update if possible, and the search
continues.

### Updating rows only when they compete

The update above touches every pair after every swap. Many rows have no
chance of containing the next best swap, so the solver postpones their
updates. It keeps a lower bound on the smallest entry of each row. A swap
can lower an entry of row $i$ by a limited amount. For the first product,
the minimum over all $j$ is at least

$$
\min \bigl( (x_i - x_{\min})(y_i - y_{\max}),\; (x_i - x_{\max})(y_i - y_{\min}) \bigr) ,
$$

which takes $O(1)$ per row once the extreme values of $x$ and $y$ are known.
The second product has the same bound. A row catches up on the swaps it has
missed only if its bound is not above the smallest known entry of the
up-to-date rows. The search picks exactly the same swaps as if every row
were current.

The gain is modest, and it is worth seeing why. The table shows the first
swaps on uniform random matrices with 1000 nodes.

| Matrices | Rows updated per swap | Missed swaps per update | Time per swap | With all rows updated |
|---|---|---|---|---|
| Symmetric | 225 | 4.2 | 161 µs | 185 µs |
| General | 304 | 3.2 | 253 µs | 259 µs |

Fewer than a third of the rows are updated per swap. But each of them has
three or four swaps to catch up on, so the amount of arithmetic is almost
the same as before. What remains is the saving in memory traffic, because a
row is loaded once for several swaps. That pays for symmetric matrices, whose
update is cheap compared to loading the row. At 3000 nodes the search takes
25% less time per swap on symmetric matrices, and 8% less on general ones.

### Rounding

A swap must lower the objective by more than $10^{-12} (1 + |f|)$, where $f$
is the objective at the start of the search. Smaller gains may be rounding
noise, and following them could make the search run in circles.

## References

- J. T. Vogelstein et al. Fast approximate quadratic programming for graph
  matching. *PLoS ONE* 10(4), e0121002, 2015.
  {doi}`10.1371/journal.pone.0121002`
- É. D. Taillard. Robust taboo search for the quadratic assignment problem.
  *Parallel Computing* 17, 443–455, 1991.
  {doi}`10.1016/S0167-8191(05)80147-4`
