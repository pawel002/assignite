# Linear assignment

{func}`~assignite.lap` follows Jonker and Volgenant (1987). It assigns most
rows with cheap reductions, then assigns each remaining row along a shortest
path. This page first shows which ideas make the solver fast. It then explains
the theory that makes the steps correct, and walks through them in the order
they run.

## Where the speed comes from

SciPy assigns every row with a shortest path search. The table starts with the
same algorithm in assignite's code and adds one technique at a time, so each row
includes everything above it. Times are in milliseconds.

| Solver | Uniform, 1024 rows | Uniform, 4096 rows | Distances, 1024 rows | Offsets, 1024 rows |
|---|---|---|---|---|
| SciPy | 20 | 720 | 41 | 300 |
| Shortest paths only | 12 | 520 | 20 | 310 |
| + Column and row reduction | 5.2 | 220 | 18 | 220 |
| + SIMD | 3.0 | 160 | 11 | 130 |
| + Shortlists | 1.1 | 24 | 11 | 110 |
| + Bidding | 1.1 | 24 | 4.6 | 7.3 |

"Distances" are squared distances between random points in the plane. "Offsets"
are uniform costs plus a random constant per row and per column.

- **[Column](#lap-column-reduction) and [row reduction](#lap-row-reduction)** come
  from the original algorithm. They assign most rows without a search.
- **[SIMD](vectorization.md)** instructions handle several columns at once.
- **[Shortlists](#lap-shortlists)** are the largest gain on large matrices. A
  search reads only the cheapest columns of a row. A lower bound for all others
  tells when they can be ignored.
- **[Bidding](#lap-bidding)** finds good prices when the costs have structure. The
  reductions leave many rows unassigned there, and each of them needs a long
  search.
- **[A compact solver](#small-linear-problems)** handles problems with up to 40
  columns, where the setup of all this would take longer than the solution.

Different inputs need different techniques. Shortlists do little for distances,
where many columns are almost equally close. Bidding is not used for uniform
costs, because the reductions already leave few rows.

(lap-prices)=
## Prices

Take a square cost matrix $C$ with $n$ rows. The solver gives every column
$j$ a price $v_j$ and looks at the *reduced costs* $c_{ij} - v_j$. If every
row $i$ is assigned to a column that minimizes its reduced cost, the
assignment is optimal. To see why, let $u_i = \min_j (c_{ij} - v_j)$. Any
assignment $\sigma$ satisfies

$$
\sum_i c_{i\sigma(i)}
= \sum_i \left( c_{i\sigma(i)} - v_{\sigma(i)} \right) + \sum_j v_j
\ge \sum_i u_i + \sum_j v_j .
$$

The right side does not depend on $\sigma$. An assignment that picks a row
minimum everywhere reaches it, so no other can be cheaper. In terms of
linear programming, $u$ and $v$ are dual variables and this is complementary
slackness.

The solver stores only $v$. All its steps keep one invariant: *every
assigned row holds a column with its smallest reduced cost*. When no row is
left unassigned, the assignment is optimal.

**Wide matrices.** With fewer rows than columns, some columns stay
unassigned, and the sum of all prices above no longer matches the sum of the
prices that are used. The argument still holds if no price is positive and
every unassigned column has price zero. Steps for wide matrices must
preserve this as well. Tall matrices are transposed first.

## Overview of a solve

| Step | Applies to | Purpose |
|---|---|---|
| Column reduction | square | Give every column its best price, assign the easy rows |
| Row reduction | all | Let unassigned rows compete for columns |
| Bidding | large square problems with many unassigned rows | Improve the prices of structured problems |
| Shortest paths | all | Assign every remaining row |

Problems with up to 40 columns take a [shorter route](#small-linear-problems).

The next table shows how many of 1024 rows are still unassigned after each
step.

| Costs | After column reduction | After row reduction | Before the shortest paths |
|---|---|---|---|
| Uniform | 367 | 101 | 101 |
| Distances | 427 | 295 | 178 |
| Offsets | 1007 | 823 | 189 |

### An example

The following matrix needs only the first two steps:

$$
C = \begin{pmatrix} 4 & 1 & 3 \\ 2 & 0 & 5 \\ 3 & 2 & 2 \end{pmatrix}
$$

| After | Prices $v$ | Row 1 | Row 2 | Row 3 |
|---|---|---|---|---|
| Column reduction | $(2, 0, 1)$ | unassigned | column 2 | column 3 |
| Row reduction | $(1, -1, 1)$ | column 2 | column 1 | column 3 |

1. **Column reduction** gives every column its smallest cost as a price, which is
   $(2, 0, 2)$. Row 2 is the cheapest for columns 1 and 2 and keeps column 2. Row 3
   gets column 3. Any other column would cost row 3 at least 1 more, so the price
   of column 3 can fall by 1.
2. **Row reduction** lets row 1 choose. Its reduced costs are $(2, 1, 2)$, so it
   takes column 2 from row 2. The gap to its second choice is 1, and the price of
   column 2 falls by that amount.
3. Row 2 chooses again. Its reduced costs are now $(0, 1, 4)$. It takes column 1,
   which is unassigned, and the price of this column also falls by 1.

The assignment costs $1 + 2 + 2 = 5$. The prices prove that this is optimal. The
smallest reduced costs of the rows are $u = (2, 1, 1)$, and $\sum_i u_i + \sum_j
v_j = 4 + 1 = 5$ is a lower bound for every assignment.

(lap-column-reduction)=
## Column reduction

Each column gets the price $v_j = \min_i c_{ij}$ and is offered to the row
that attains the minimum. All reduced costs are now non-negative, and a row
that accepts such a column has a reduced cost of zero there, which is its
minimum. A row that is the cheapest for several columns keeps one of them.

The minimum and the row that attains it are tracked together for eight
columns at a time. Only strictly smaller costs replace an owner. Ties go to
the diagonal, so a constant matrix yields the identity.

A *reduction transfer* follows. If a row was offered only one column, that
column's price falls by the gap to the row's second smallest reduced cost.
The row still prefers its column, while the column becomes less attractive
to all other rows.

This step is limited to square matrices, because it gives non-zero prices to
columns that a wide problem may leave unassigned.

(lap-row-reduction)=
## Row reduction

An unassigned row $i$ finds its smallest reduced cost $b_1$ in column $j$ and
its second smallest $b_2$. It takes column $j$, evicts the previous owner,
and lowers $v_j$ by $b_2 - b_1$. The row is now indifferent between its two
best columns, so the invariant holds. The evicted row tries next. If $b_1 =
b_2$, the price cannot fall. The row then takes the second column if the
first one is in use, and an evicted row has to wait for the next pass.

Prices only fall here, and only for a column that is being assigned.
Unassigned columns of a wide matrix therefore keep their price of zero.

The step finds the two smallest values of a row in one pass without knowing
where they are:

```{literalinclude} ../../assignite/_core/lap.h
:language: cpp
:start-at: "Pack low = simd::broadcast(infinity), next = low;"
:end-before: "second = infinity;"
:dedent: 8
```

Each of the eight lanes keeps its own smallest and second smallest value.
The overall minimum is the smallest of the eight `low` values. The runner-up
is either another lane's `low` or the winning lane's `next`. The column index
is looked up afterwards, which keeps index bookkeeping out of the loop.

On smooth costs, rows can keep undercutting each other by tiny amounts for a
very long time. The step therefore has a budget: two passes, each with at
most two row scans per unassigned row.

(lap-bidding)=
## Bidding for structured costs

On structured costs, column reduction can fail badly. If one row is cheaper
than all others by a constant, it is the cheapest choice for every column
and only one row gets assigned. The constant is irrelevant to the optimum,
but the reductions so far cannot see that.

A large square problem with too many unassigned rows goes through a few
rounds of an auction (Bertsekas, 1988). Too many means more than half of the
rows from 128 rows on, or more than a fifth from 512 rows on. The rounds use
row reduction with one change. A price falls by $b_2 - b_1 + \varepsilon$, so
each bid makes progress even when the two best columns tie. The resulting
assignment is only optimal up to $\varepsilon$ per row, so the solver throws
it away and keeps the prices. In a square problem any prices are a valid
start. The next round divides $\varepsilon$ by 8, and regular row reduction
finishes.

The first $\varepsilon$ is a multiple of a typical gap $b_2 - b_1$, sampled
from eight rows. The range of the costs would be a poor scale, because a
single forbidden or very expensive pair would dominate it.

**Sorted problems.** If $c_{ij} = x_i y_j + r_i + s_j$, sorting rows by $x$
and columns by $y$ in opposite orders gives an optimal assignment. When more
than 80% of the rows are unassigned, the solver tests for this. Differences
between two columns reveal the order of $x$, and differences between two rows
reveal the order of $y$. It builds the sorted assignment, derives prices from
neighboring pairs, and checks the optimality condition for every entry. If the
check fails, nothing is lost but one pass over the matrix.

## Shortest augmenting paths

A row that is still unassigned may only find columns that belong to other rows.
It can take one of them if the owner moves to another column, whose owner may
have to move as well. This chain is an *augmenting path*. It ends at an unassigned
column, and afterwards one more row is assigned.

![Row 1 is unassigned. It takes column 2 from row 2, and row 2 moves to column 1,
which was unassigned. Row 3 keeps column 3.](augmenting_path.svg)

The figure shows the example from above, with a search in place of the row
reduction. Row 1 takes column 2, and its owner moves to column 1.

The cheapest path keeps the assignment optimal, and Dijkstra's algorithm finds it.
The nodes are columns, and a path alternates between taking a new column and
moving on to the row that owned it. The search for row $s$ keeps a distance $d_j$
for every column:

- Row $s$ reaches column $k$ at distance $c_{sk} - v_k$.
- After visiting column $j$ at distance $d_j$, its owner $i$ reaches column
  $k$ at distance $d_j + (c_{ik} - v_k) - (c_{ij} - v_j)$.

The last difference is never negative, because row $i$ holds its cheapest
column $j$. This is the condition Dijkstra's algorithm needs. The search
visits columns in order of distance and stops at the nearest unassigned one,
at distance $D$. Every row on the path moves to the next column. Then
$v_j$ falls by $D - d_j \ge 0$ for each visited column, which restores the
invariant.

(lap-shortlists)=
### Shortlists

A textbook implementation updates the distance of every column at every
visit. On a 4096 × 4096 matrix with uniform costs there are about 78,000
visits, and each would read 32 kB of costs. Almost all of these updates are
useless, since most columns are far too expensive to matter.

Each row therefore keeps a shortlist of the six packs of eight columns with
its smallest reduced costs, together with the smallest reduced cost outside
the shortlist.

![Bar chart of the smallest reduced cost in each pack of a row. The six
lowest packs are on the shortlist. All others lie at or above a dashed line,
the bound.](shortlist.svg)

A visit updates only the columns on the shortlist. The bound accounts for the
rest. Let $\beta_i$ be the smallest reduced cost of row $i$ outside its
shortlist at the time the list was built. Two facts make it useful:

1. **The bound stays valid.** Prices only ever fall, so reduced costs only
   ever rise. A column outside the list has a reduced cost of at least
   $\beta_i$ at any later time. Rounding does not break this, because a
   rounded difference never shrinks when the subtracted price falls.
2. **The bound translates to a distance.** Every skipped column lies at
   distance $\beta_i - o$ or further, where $o = c_{ij} - v_j - d_j$ is the
   offset of the visit.

The search keeps these distances in a heap. Before it accepts the closest
column, it checks whether a skipped part could be as close:

```{literalinclude} ../../assignite/_core/lap.h
:language: cpp
:start-at: "relax(start_row, 0);"
:end-before: "if (free_distance_ == infinity) return false;"
:dedent: 8
```

If so, `relax_skipped` first rebuilds an outdated shortlist with current
prices, which usually raises the bound. If the list was already up to date,
it reads the whole row. In both cases the search accepts a column only when
no unseen one can be closer. The result is exact, whatever the shortlists
contain. They affect only the time.

| Costs | Rows | Visits | Share of a row read per step |
|---|---|---|---|
| Uniform | 256 | 903 | 19% |
| Uniform | 1024 | 8,907 | 5.0% |
| Uniform | 4096 | 77,746 | 1.3% |
| Distances | 1024 | 3,818 | 41% |
| Offsets | 1024 | 17,349 | 5.0% |

Building a list costs one scan of the row. On uniform costs this happens
about once per row for the entire solve. Points that are close in space
have many similar distances, so shortlists help less there. If lists keep
falling short, the solver stops using them and reads whole rows. Matrices
with up to 144 columns always do.

### Inside the search

**Visited columns need no flag.** The search works on a copy of the prices
and sets the price of a visited column to $-\infty$. Its reduced cost
becomes $+\infty$ and it can never be the minimum again.

**Finding the closest column takes two levels.** The solver keeps the
minimum distance of every pack. The closest column follows from a scan over
these minima, an eighth of the columns, and a lookup inside one pack.

**Predecessors are not stored.** Recording which row last improved each
distance would add a second array to the innermost loop. Only the few
columns on the final path need a predecessor. The solver recovers them
backwards by asking which visited row reproduces the column's distance.
Because it repeats the same floating-point operations on the same numbers,
comparing for equality is safe.

## Shapes with shortcuts

**Very wide matrices.** If each row has a different cheapest column, those
columns are the solution. This is likely when the square of the number of
rows does not exceed the number of columns. In that case the solver checks
it directly. If two rows collide, the rows assigned so far are kept, since
their choices are optimal at zero prices.

**Tall matrices** are copied in transposed form. See
[Vectorization and memory](#transposing-without-cache-conflicts)
for a surprising detail of that copy.

(small-linear-problems)=
## Small problems

For a problem with ten rows, preparing shortlists and workspaces takes longer
than finding the solution. Problems with up to 40 columns therefore go to
`SmallAssignment` in `small_lap.h`, a compact solver that also computes the
bounds of [branch and bound](exact_search.md). It has three steps.

1. Every row gets its smallest cost as a price $u_i$.
2. Square problems get column prices $v_j$ in the same way from what is left.
   Each column is offered to a row for which $c_{ij} - u_i - v_j = 0$.
3. Every row that is still unassigned gets a column along a shortest path.

There are no shortlists and no bidding. When several columns are equally
close, the search ends at an unassigned one. Without this rule, a constant
matrix would make every search visit all assigned columns first.

The workspace lives on the stack, so setting it up takes a few nanoseconds.
If the sum of all prices is not finite, the problem is infeasible or its costs
overflow. The general solver then starts over and decides.

What remains is the cost of the call itself. The binding compares the type of
the input directly, creates the two index arrays with a single NumPy call each
and keeps the GIL for matrices with up to 256 entries. The table shows complete
calls from Python for uniform costs.

| Size | assignite 0.2.1 | assignite 0.2.2 | SciPy 1.18 |
|---|---|---|---|
| 1 × 1 | 0.63 µs | 0.20 µs | 0.29 µs |
| 3 × 3 | 0.75 µs | 0.26 µs | 0.39 µs |
| 10 × 10 | 1.26 µs | 0.56 µs | 1.52 µs |
| 20 × 20 | 2.28 µs | 1.44 µs | 5.62 µs |
| 40 × 40 | 5.08 µs | 4.00 µs | 22.4 µs |

Each time is an average over 1024 different matrices. Repeating only 50
matrices halves SciPy's time for 10 × 10, probably because the processor learns
to predict their branches.

The limit of 40 columns is a compromise. Between 28 and 40 columns, the
compact solver is 1.2 to 1.5 times faster on square matrices and for distances.
For uniform costs on slightly wide matrices, such as 32 × 40, the general solver
would be up to 6% faster, and up to 1.2 times faster on an AMD EPYC 9334.

(lap-warm-starts)=
## Warm starts

FAQ and the alternating algorithm solve long sequences of similar problems.
Starting from the previous prices is the obvious idea, but using them
directly works poorly. No row is assigned at first, and all rows compete
again.

Instead, the old prices $p$ are turned into row offsets, and the usual column
reduction runs on what remains:

$$
u_i = \min_j \left( c_{ij} - p_j \right), \qquad
v_j = \min_i \left( c_{ij} - u_i \right).
$$

If the costs have not changed, $u$ and $v$ are optimal right away and every
column finds its old partner. After a small change, most columns still do.
Ties go to the previous partner. Bad prices cost time but cannot cause a
wrong result, because all later steps start from the new $v$.

Both minima are computed row by row. The second pass over a row finds it in
cache, so the row offsets cost little. For a 1000 × 1000 matrix whose entries
changed slightly, a warm solve takes 0.9 ms and a cold one 1.4 ms.

## Tried and dropped

These ideas were prototyped and measured, but did not earn their complexity.

- **A final auction with a small $\varepsilon$** before the shortest paths.
  It removed 90% of the visits at 4096 rows, but only 16% of the time. By
  then, reading the matrix dominates.
- **Prices from a random subproblem.** Solving a half-size sample first and
  extending its prices was slower than a cold start for most of 14 cost
  structures.
- **Shortlists that grow on demand.** When six packs are not enough, there
  are usually hundreds of nearly equal columns, and longer lists cost more
  than they save.
- **Bidding in single precision** with a final repair in double precision.
  This gave 1.2 to 1.5 times on structured problems with 2048 rows, but
  nothing at 1024.

## References

- R. Jonker and A. Volgenant. A shortest augmenting path algorithm for dense
  and sparse linear assignment problems. *Computing* 38, 325–340, 1987.
  {doi}`10.1007/BF02278710`
- D. P. Bertsekas. The auction algorithm: A distributed relaxation method for
  the assignment problem. *Annals of Operations Research* 14, 105–123, 1988.
  {doi}`10.1007/BF02186476`
- D. F. Crouse. On implementing 2D rectangular assignment algorithms. *IEEE
  Transactions on Aerospace and Electronic Systems* 52(4), 1679–1696, 2016.
  {doi}`10.1109/TAES.2016.140952`
