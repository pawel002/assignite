# Exact quadratic search

Two methods of {func}`~assignite.qap` find an optimal solution: brute force
(`"bf"`) and branch and bound (`"bb"`). They walk the same tree. Brute force visits
all of it and makes each visit as cheap as possible. Branch and bound spends more
time per node to visit far fewer of them. The notation is the same as on the
[previous page](#qap-notation).

## Where the speed comes from

**Brute force** shares work between permutations. Times are for one thread.

| Scoring | Time per permutation |
|---|---|
| Each permutation from scratch, 10 nodes | 37 ns |
| [Partial sums shared in a tree](#bf-tree) | 3.6 ns |
| + [Table for the last four positions](#bf-table) | 1.0 ns |

At this rate all 479 million permutations of 12 nodes take half a second.

**Branch and bound** proves that most of the tree cannot contain a better solution.
The table shows what happens without each technique. The search starts from an
optimal solution, so it only has to prove optimality. It uses one thread, and times
are in milliseconds. "Random" problems have independent uniform entries, "tai12a" is
from QAPLIB, and "Grid" places 16 facilities with sparse flows on a 4 × 4 grid.

| Problem | Nodes | Full solver | No inherited bounds | No early stop | No symmetry |
|---|---|---|---|---|---|
| Random, 12 nodes | 21,226 | 38 | 51 | 45 | 38 |
| Random, 14 nodes | 355,425 | 960 | 1296 | 1162 | 998 |
| tai12a | 468 | 1.6 | 2.4 | 1.7 | 1.6 |
| Grid, 16 nodes | 1,158 | 7.1 | 12.8 | 8.3 | 55.8 |

- **[The bound](#bb-bound)** does most of the work. On the random problem with 12
  nodes, the search visits 21,226 nodes of a tree with 479 million leaves.
- **[Inherited bounds](#bb-inherited)** rule out many nodes with a single addition,
  before their own bound is computed.
- **[The early stop](#bb-early-stop)** ends the computation of a bound as soon as it is
  high enough.
- **[Symmetry](#bb-symmetry)** skips layouts that are mirrored or rotated copies of
  others.

The number of nodes shows how much depends on the problem itself. Random matrices
have no structure that a bound could use, and two more nodes take 25 times longer.
Real layouts are often much easier.

(bf-tree)=
## The search tree

The search fills the positions $0, 1, \dots, n-1$ in this order. A node at
depth $d$ has fixed the values of the first $d$ positions, and each of its
children tries one of the $r = n - d$ remaining values for the next one.

Every node keeps a small matrix $W$. The entry $W_{pv}$ is the cost of
putting value $v$ at a remaining position $p$, counting only the
interactions with positions that are already filled. Two things follow.
Placing a value raises the objective by an amount that is read off directly,
$W_{pv} + A_{pp} B_{vv}$. And the matrix of a child follows from that of its
parent in $O(r^2)$: when value $x$ goes to position $q$,

$$
W'_{pv} = W_{pv} + A_{pq} B_{vx} + A_{qp} B_{xv} .
$$

There are $n!/r!$ nodes with $r$ remaining positions, so the updates for the
whole tree take

$$
\sum_{r} \frac{n!}{r!}\, r^2 \le 2e \cdot n!
$$

steps. That is a constant amount of work per permutation, although
evaluating a single permutation from scratch takes $n^2$.

The matrices of all depths are allocated once. For nodes with five or six
remaining positions the size is a template parameter, so the compiler can
unroll the loops.

## Brute force

(bf-table)=
### The last four positions

Almost all nodes of the tree lie near its leaves. The last levels therefore
decide the speed, and the search replaces them by a table.

With four positions left, 24 arrangements of four values remain. Their cost
has two parts. The interactions with the filled positions are in $W$. The
interactions among the last four positions depend only on which four values
are left and how they are arranged, not on the rest of the permutation.
There are only $\binom{n}{4}$ sets of four values, so these scores are
computed once, before the search starts.

A node with four positions left then scores 24 permutations with about four
additions each: three for the entries of $W$ and one for the entry of the
table. A vectorized minimum over the 24 scores tells whether any of them is
an improvement.

The table has 2 MB at 24 nodes and grows with $n^4$. Larger problems, which
only branch and bound can handle, compute the 24 scores when needed.

### Threads and ties

The first two positions split the tree into $n(n-1)$ parts, and the threads
take one part after another. Each part returns its best permutation. If
several permutations are optimal, the result is always the lexicographically
smallest, whatever the number of threads. Within a part, the search runs in
lexicographic order and only accepts strict improvements. Afterwards, the
first part with the smallest value wins. For floating-point input, rounding
decides which scores count as equal.

## Branch and bound

Branch and bound computes a lower bound on the objective of all permutations
below a node. If the bound is not smaller than the best known solution, the
*incumbent*, the whole subtree is skipped.

(bb-bound)=
### The Gilmore-Lawler bound

Consider a node with objective $c$ so far. Suppose a completion puts value
$v = p(i)$ at the remaining position $i$. This position contributes

$$
W_{iv} + A_{ii} B_{vv} + \sum_{k \ne i} A_{ik} B_{v\,p(k)},
$$

where $k$ runs over the other remaining positions. The sum pairs the entries
of row $i$ of $A$ with the entries of row $v$ of $B$ in an unknown order. By
the rearrangement inequality, it is smallest when one row is sorted in
ascending and the other in descending order. This gives a cost $C_{iv}$ that
is never too high, whatever the completion looks like. Every completion
selects one entry per row and column of $C$, so

$$
c + \min_{q} \sum_i C_{i\,q(i)}
$$

is a lower bound. It takes one linear assignment problem. This bound goes
back to Gilmore (1962) and Lawler (1963).

Computing $C$ takes $O(r^3)$ steps. Three details keep them fast:

- **Rows of $A$ are sorted once per depth.** The remaining positions are the
  same for all nodes at a depth, since positions are filled in a fixed order.
- **Rows of $B$ are never sorted at a node.** The remaining values differ
  from node to node, but each row of $B$ is sorted once at the start. A node
  filters the sorted row down to the remaining values. The loop has no
  branches: it writes every entry and advances the output position only if
  the value is available, so the next entry overwrites an unavailable one.
- **The products are vectorized over the values.** The sorted rows of $B$
  are stored by rank, so eight entries of $C$ are updated at once.

(bb-early-stop)=
### A small assignment solver that can stop early

The assignment problems have at most $n$ rows, and there can be millions of
them. Setting up the [general solver](linear_assignment.md) would take
longer than solving them. `SmallAssignment` is a compact replacement: row
and column reduction, then shortest augmenting paths on packs of eight
columns. It also solves [small linear problems](#small-linear-problems).

It maintains a row price $u_i$ and a column price $v_j$ with $u_i + v_j \le
C_{ij}$ at every stage. Any such prices satisfy

$$
\sum_i u_i + \sum_j v_j \le \sum_i C_{i\,q(i)} \quad \text{for every } q,
$$

so their sum is a valid lower bound at any time, not only at the end. It
never falls, and most steps raise it. As soon as it reaches the incumbent, the
node is known to be useless and the solver stops. In the instances below,
between 73% and 83% of the assignment problems stopped early.

(bb-inherited)=
### Bounds inherited from the parent

The final prices contain more information than the bound itself. The reduced
cost $C_{ij} - u_i - v_j \ge 0$ is the least amount by which the bound rises
if row $i$ must use column $j$. The first row of $C$ is the position that the
children fill. For each child, bound plus reduced cost is thus a lower bound
that costs one addition. If it reaches the incumbent, the child is skipped
without building its matrix $W$, let alone $C$.

This rules out 38% of the children on random problems and about half on the
grid and QAPLIB instances. The remaining children get their own bound and are
explored in order of these bounds, best first. The incumbent may improve in
the meantime, so the bound is checked again before a child is entered.

At nodes with six or fewer remaining positions the bound no longer pays
off. Children that survive the inherited bound are enumerated, using the
table for the last four positions.

(bb-symmetry)=
### Symmetry

Many quadratic problems are symmetric. Facilities are often placed on a grid,
and turning or reflecting the grid does not change any distance. Each layout
then has several equivalent copies, and a search without knowledge of this
proves the same fact again for each of them.

A *symmetry* is a relabeling $g$ of the values with

$$
B_{g(u)\,g(v)} = B_{uv} \quad \text{and} \quad L_{i\,g(v)} = L_{iv}
\quad \text{for all } i, u, v .
$$

If $p$ is a permutation, $g(p(\cdot))$ has the same objective. The search
uses this rule: *skip value $v$ at a node if some symmetry leaves all values
placed so far unchanged and maps $v$ to a smaller value.*

![A 4 by 4 grid. The sixteen cells fall into three classes, corners, edges
and center, and one cell of each class is marked as the only first choice
that is explored.](grid_symmetry.svg)

For the first position on a 4 × 4 grid, 3 of 16 values remain: a corner, an
edge and a center cell.

**Why the rule is safe.** Take a skipped value $v$ and its symmetry $g$.
Since $g$ leaves the placed values unchanged, it maps the permutations in the
subtree of $v$ one to one to those in the subtree of $g(v)$, with equal
objectives. Both subtrees have the same best value. If $g(v)$ is skipped as
well, the argument repeats with an even smaller value. This must end,
necessarily at a value that is not skipped. So the best objective among all
children is also attained by a child that is explored.

The proof needs no particular set of symmetries. An incomplete set only means
less pruning, so the solver can stop looking for them at any time. It builds
symmetries value by value with backtracking. A value and its image must have
the same diagonal entry, the same column of $L$ and, up to their order, the
same entries in their rows and columns. The image must also agree with all
earlier choices. This search ends after 2000 symmetries or 200,000
comparisons.

With each placed value, the symmetries that move it drop out of the list.
After a few levels usually none are left, and the check costs almost nothing.

**Symmetries of $A$** are equally useful. Exchanging the roles of $A$ and $B$
inverts the permutation and transposes $L$, but keeps the objective. The
solver looks for symmetries in both matrices and puts the one with fewer
distinct first choices in the role of $B$.

### The order of the positions

The order in which positions are filled is free, and the search prunes more if
the important decisions come first. The solver sorts the positions by how
much their entries in $A$ deviate from the mean, largest first. In a flow
matrix, these are the facilities with unusually strong connections. The rows
of $A$ that remain for later vary less. The bound suffers less from pairing
their entries freely. For a constant row, every pairing even gives the same
sum.

Problems with fewer than eight nodes use neither symmetries nor a special
order. They are solved faster than the preparation would take.

### The starting solution

A good incumbent prunes from the first node on. For more than ten nodes, the
search starts from the result of FAQ followed by the
[local search](#qap-local-search). For up to ten nodes
the local search alone is good enough. In both cases a starting solution of
the caller takes precedence.

### Threads

As in brute force, the first two positions split the tree. Prefixes that are
redundant by symmetry, or whose bound already reaches the incumbent, are
dropped. The others are sorted by their bounds, so that the most promising
parts run first and improve the incumbent early. The threads share its value
through an atomic variable, so an improvement found by one of them helps all
others.

The optimal value does not depend on the number of threads. The number of
visited nodes does, since it depends on when an improvement is found. If
several permutations are optimal, the returned one may vary too.

## Exact results for integers

The search computes in `float64`, which represents all integers up to
$2^{53}$. If both matrices are integers and $n^2 \max|A| \max|B| \le 2^{49}$,
every partial sum, bound and price is an integer within that range. No
rounding takes place, and the result is exactly optimal. The remaining four
bits are a reserve for the prices inside the assignment solver.

If the matrices exceed the limit, the solver tries to shrink them. A constant
subtracted from all off-diagonal entries changes the score of every
permutation by the same amount, and so does a constant subtracted from the
diagonal. Afterwards, each matrix is divided by the greatest common divisor
of its entries. If that is not enough, the solver raises an error instead of
returning a result that may be wrong. For floating-point input, permutations
whose scores differ by less than the rounding error cannot be told apart.

## Tried and dropped

- **A stronger bound.** The dual ascent bound of Hahn and Grant (1998)
  improves the Gilmore-Lawler bound by moving costs between subproblems. An
  unoptimized prototype visited 2 to 9 times fewer nodes, but each node took
  so much longer that it lost on every problem tried, with up to 18 nodes. On
  the QAPLIB instance had16 it took 9.5 s instead of 0.5 s. Such bounds pay
  off on larger problems, which this package does not aim to solve exactly.
- **Choosing the next position or value at each node** instead of a fixed
  order. It brought no overall speedup, and on grids it increased the number
  of nodes.

## References

- P. C. Gilmore. Optimal and suboptimal algorithms for the quadratic
  assignment problem. *Journal of the Society for Industrial and Applied
  Mathematics* 10(2), 305–313, 1962. {doi}`10.1137/0110022`
- E. L. Lawler. The quadratic assignment problem. *Management Science* 9(4),
  586–599, 1963. {doi}`10.1287/mnsc.9.4.586`
- P. Hahn and T. Grant. Lower bounds for the quadratic assignment problem
  based upon a dual formulation. *Operations Research* 46(6), 912–922, 1998.
  {doi}`10.1287/opre.46.6.912`
