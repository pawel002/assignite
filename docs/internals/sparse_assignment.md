# Sparse linear assignment

`LapSparseSolver` in `lap_sparse.h` solves problems in which most pairs are
forbidden. It relies on the same theory as the
[dense solver](#lap-prices): columns have prices, and an
assignment is optimal if every row holds a column with its smallest reduced
cost. This page covers what changes when the matrix is sparse.

## Overview of a solve

| Step | Applies to | Purpose |
|---|---|---|
| Column reduction | square | Give every column its best price, assign the easy rows |
| Row reduction | all | Let unassigned rows compete for columns |
| Bidding | square, more than 10 unassigned rows | Improve the prices |
| Shortest paths | all | Assign every remaining row |

The matrix is stored in CSR format, so the entries of a row lie next to each
other. The solver never needs the entries of a column. Tall matrices are solved
as their transpose, which is the CSC format of the same matrix.

## Searching without reading all columns

The dense search looks for the closest column by scanning the distances of all
columns. On a sparse graph this takes far longer than updating the few distances
that a visit changes. The sparse solver keeps the columns it has reached in a
heap, so the cost of a search depends only on the part of the graph it explores:

```{literalinclude} ../../assignite/_core/lap_sparse.h
:language: cpp
:start-at: "relax(start_row, 0);"
:end-before: "if (free_distance_ == infinity) return false;"
:dedent: 8
```

Three details keep the heap small and the search short.

- When a distance improves, the column is added again. The older entry no longer
  matches the stored distance and is skipped when it comes up.
- An unassigned column never enters the heap. It only updates `free_distance_`,
  the length of the best path so far, and entries at that distance or further
  are ignored from then on.
- After a search, only the distances of the columns it has reached are reset.

The dense solver finds the path backwards by looking up the costs of single pairs.
In a CSR matrix, each lookup would have to search a row. The sparse solver stores
the row from which it reached each column instead.

## Shortlists for long rows

Rows with more than 12 entries get a shortlist of their 8 cheapest entries and a
lower bound for the others. Both work as [described for the dense
solver](#lap-shortlists). The bound goes into the same heap as
the columns. When it comes up, the search has reached the point where the other
entries can matter, and it reads the whole row.

Row reduction uses the shortlists too. It needs the two smallest reduced costs of
a row. If the second one on the shortlist is below the bound, the rest of the row
cannot contain a smaller one. Otherwise the list is rebuilt with current prices.

## Taking turns

In a row reduction, an evicted row can try again at once or wait until all others
had their turn. The dense solver lets it try again at once. On sparse graphs a few
neighboring rows can then use up the whole budget while others never get a turn.
Here, evicted rows go to the end of the queue. For a grid of 250,000 cells this
cut the time of a solve from 550 to 210 ms.

## Bidding on almost every square problem

The dense solver bids only if many rows are still unassigned. In a sparse graph,
bidding pays off much earlier. A search that starts with inaccurate prices visits
a large part of the graph, and it does so for every remaining row. Bidding rounds
cost about as much as a few passes over the matrix.

A round lets all rows bid for columns, as [described for the dense
solver](#lap-bidding), with an extra price
step of $\varepsilon$. The best $\varepsilon$ depends on the graph, so the solver
looks for it:

1. It starts with a typical gap between the two cheapest columns of a row.
2. If more than 2% of the rows are left after a round, $\varepsilon$ is too small
   to settle the conflicts. The next round multiplies it by 4.
3. Once a round leaves fewer rows, two more rounds follow, each with a tenth of
   the previous $\varepsilon$. They make the prices more accurate.

Only the prices are kept. A row reduction without the extra step then assigns
most rows exactly.

| Graph | Rows | Unassigned rows before and after | Columns visited without and with bidding | Time without and with bidding |
|---|---|---|---|---|
| OR-Library `assignp800` | 800 | 77 → 21 | 2,800 → 700 | 0.40 → 0.73 ms |
| OR-Library `assignp5000` | 5,000 | 307 → 14 | 61,000 → 400 | 6.3 → 2.5 ms |
| Random, 10 entries per row | 10,000 | 377 → 15 | 278,000 → 3,800 | 28 → 3.9 ms |
| Random, 10 entries per row | 100,000 | 3,699 → 407 | 9,350,000 → 85,000 | 1,020 → 56 ms |
| 20 nearest neighbors | 5,000 | 735 → 98 | 407,000 → 235,000 | 99 → 72 ms |

Small problems can lose a little. The limit of 10 unassigned rows was the best
choice on average for random graphs with 250 to 4,000 rows.

Rectangular problems skip this step. Their unassigned columns must keep a price
of zero, so prices from an earlier round are not a valid start. They rarely need
it, because spare columns prevent most conflicts.

## What the shortlists contribute

| Graph | Rows | Entries per row | Time without shortlists | With shortlists |
|---|---|---|---|---|
| Random | 1,000 | 200 | 2.0 ms | 0.60 ms |
| Random | 3,000 | 300 | 12 ms | 3.7 ms |
| 20 nearest neighbors | 5,000 | 20 | 53 ms | 72 ms |

They help rows with hundreds of entries. Neighboring points have many similar
distances, so there the lists often fall short and the rows are read anyway.

## Comparison

Complete calls from Python. SciPy 1.18 provides the same function, and `lapmod`
from lapx 0.13 solves square problems.

| Graph | Size | assignite | lapx | SciPy |
|---|---|---|---|---|
| Random, 3 entries per row | 10 × 10 | 1.6 µs | 7.3 µs | 17 µs |
| Random, 10 entries per row | 1,000 × 1,000 | 0.18 ms | 0.76 ms | 1.1 ms |
| OR-Library `assignp5000` | 5,000 × 5,000 | 2.5 ms | 10 ms | 11 ms |
| Random, 10 entries per row | 10,000 × 10,000 | 4.0 ms | 66 ms | 83 ms |
| Random, 10 entries per column | 6,000 × 5,000 | 0.36 ms | not supported | 18 ms |
| 10 nearest neighbors | 1,000 × 1,000 | 1.7 ms | 9.3 ms | 1,080 ms |

The last row shows a weak spot of SciPy's solver. Its row reduction has no budget,
so rows that compete for the same columns can undercut each other by tiny amounts
for a very long time.

## Tried and dropped

- **One search from all unassigned rows at once**, to explore shared regions only
  once. The gain was small.
- **Keeping the assignment from the bidding rounds** and repairing the prices
  where it is not optimal. Starting again with an exact row reduction is simpler and
  was just as fast.

## References

- R. Jonker and A. Volgenant. A shortest augmenting path algorithm for dense
  and sparse linear assignment problems. *Computing* 38, 325–340, 1987.
  {doi}`10.1007/BF02278710`
- D. P. Bertsekas. The auction algorithm: A distributed relaxation method for
  the assignment problem. *Annals of Operations Research* 14, 105–123, 1988.
  {doi}`10.1007/BF02186476`
- J. E. Beasley. OR-Library: distributing test problems by electronic mail.
  *Journal of the Operational Research Society* 41, 1069–1072, 1990.
  {doi}`10.1057/jors.1990.166`
