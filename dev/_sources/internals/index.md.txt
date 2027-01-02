# Inside the solvers

This section explains how the solvers work and where their speed comes from.
Nothing here is needed to use the package. It is meant for readers who want to
understand the algorithms, check their correctness or change the code. The
[user guide](../user_guide/index.md) covers everything else.

| Page | Covers | Source |
|---|---|---|
| [Linear assignment](linear_assignment.md) | `lap`: prices, reductions, shortest paths, shortlists, small problems, warm starts | `assignite/_core/lap.h`, `assignite/_core/small_lap.h` |
| [Sparse linear assignment](sparse_assignment.md) | `lap_sparse`: searching with a heap, bidding, shortlists for long rows | `assignite/_core/lap_sparse.h` |
| [Quadratic heuristics](quadratic_heuristics.md) | `qap` with `"faq"` and `"aa"`: gradients, warm starts, swap-based local search | `assignite/_qap.py`, `assignite/_core/qap.h` |
| [Exact quadratic search](exact_search.md) | `qap` with `"bf"` and `"bb"`: brute force, branch and bound, bounds, symmetry | `assignite/_core/qap.h` |
| [Vectorization and memory](vectorization.md) | SIMD packs, sentinels, cache behavior, rounding, threads | `assignite/_core/simd.h` |

```{toctree}
:maxdepth: 2
:hidden:

linear_assignment
sparse_assignment
quadratic_heuristics
exact_search
vectorization
```

## Where the speed comes from

The solvers start from well-known algorithms. Most of their speed comes from
proving that a piece of work is unnecessary and then skipping it. The rest comes
from doing the remaining work with SIMD instructions and few cache misses.

| Function | Starting point | What makes it faster |
|---|---|---|
| `lap` | Jonker-Volgenant | [Shortlists](#lap-shortlists) let a search read a small part of each row: up to 7× on large matrices. [Bidding](#lap-bidding) finds good prices for structured costs: 2× to 15×. [SIMD](vectorization.md) adds 1.4× to 1.8×. |
| `lap_sparse` | Jonker-Volgenant | [Bidding](#sparse-bidding) saves long searches: 2× with 1,000 rows, 20× with 100,000. [Shortlists](#sparse-shortlists) help rows with hundreds of entries: 3×. |
| `qap`, `"faq"` | Frank-Wolfe | `lap` solves the assignment problems: 3× to 7×. [One gradient per iteration](#faq-gradient) saves matrix products: 2×. [Low-rank updates](#qap-gradient), [warm starts](#faq-warm-starts) and [a sort](#faq-first-step) add another 2× to 3×. |
| `qap`, `"aa"` | Alternating minimization | Low-rank updates and warm starts: 4× to 5×. The [local search](#qap-local-search) gets the gains of all swaps from one gradient: 90× for 1,000 nodes. |
| `qap`, `"bf"` | Enumeration | [Shared partial sums](#bf-tree) and [a table for the last four positions](#bf-table): 37×. |
| `qap`, `"bb"` | Gilmore-Lawler bound | [Symmetry](#bb-symmetry): 8× on a grid. [Inherited bounds](#bb-inherited): 1.3× to 1.8×. [An early stop](#bb-early-stop): 1.1× to 1.2×. |

Every solver page has a section with this title. It shows what each technique
contributes, usually as a table that starts with the textbook algorithm and adds
one technique at a time.

## How the code is organized

A call passes through three layers.

1. **Python** (`_lap.py`, `_qap.py`) holds the public functions `lap`,
   `lap_sparse` and `qap`. For quadratic problems it validates the input, builds
   the result and drives FAQ and the alternating algorithm. Their time goes into
   matrix products and linear assignment problems, so a Python loop around those
   costs next to nothing, and NumPy's BLAS does the products. For sparse problems
   it picks the row or column format, so that the kernel always assigns every row.
2. **Bindings** (`_lap_cpp.cpp`, `_qap_cpp.cpp`) pass pointers to the C++
   kernels and release the GIL while they run, except for tiny linear
   problems. The linear binding also converts its input to a contiguous
   `float64` or `float32` array, because Python code would take longer than
   solving a tiny problem.
3. **Kernels** (`_core/*.h`) are header-only C++17 without dependencies.
   They hold every loop that is too fine-grained for Python: the linear
   assignment solvers, the tree searches and the local search.

## Recurring ideas

The same few ideas appear in all solvers.

**Read less memory.** The arithmetic in these algorithms is simple. For
large inputs, most of the time goes into bringing matrix entries to the
processor. The largest gains come from not looking at an entry at all.

**Bound first, compute later.** A cheap lower bound often proves that a
piece of work cannot change the result. Shortlists, search tree pruning and
the swap search all rely on this.

**Carry results over.** Successive subproblems are similar. Prices,
assignments, gradients and reduced costs from one step give the next step a
head start.

**Keep hot loops free of branches.** Infinite prices and penalties replace
conditions inside loops, so a loop does the same work for every entry and
vectorizes well.

**Stay exact.** Each shortcut in an exact solver either proves that the
skipped work does not matter, or falls back to doing it. The pages explain
why each of these proofs holds.

## What it adds up to

The table compares assignite with SciPy 1.18 on random inputs.

| Problem | assignite | SciPy | Ratio |
|---|---|---|---|
| `lap`, 10 × 10, uniform costs | 0.56 µs | 1.5 µs | 2.7 |
| `lap`, 1024 × 1024, uniform costs | 1.4 ms | 23 ms | 16 |
| `lap`, 4096 × 4096, uniform costs | 22 ms | 646 ms | 29 |
| `lap`, 1024 × 1024, squared distances in the plane | 6.2 ms | 40 ms | 6 |
| `lap`, 1024 × 1024, uniform costs with row and column offsets | 5.8 ms | 298 ms | 51 |
| `lap`, 100 × 10000, uniform costs | 0.20 ms | 1.7 ms | 8 |
| `lap`, 2000 × 1000, uniform costs | 1.5 ms | 8.4 ms | 5 |
| `lap_sparse`, 1000 × 1000, 10 random entries per row | 0.18 ms | 1.1 ms | 6 |
| `lap_sparse`, 10000 × 10000, 10 random entries per row | 4.0 ms | 83 ms | 21 |
| `qap` with FAQ, 100 nodes, uniform weights | 1.1 ms | 8.7 ms | 8 |
| `qap` with FAQ, 1000 nodes, uniform weights | 0.20 s | 3.2 s | 16 |

(about-the-numbers)=
## About the numbers

Unless they name another machine, measurements in this section come from an
Apple M4 with Clang 21 and NumPy built on Accelerate, in December 2026. Unless
a page says otherwise, timings of single techniques measure the C++ kernel on
one thread. To see what a technique contributes, it was switched off in a copy
of the source and everything else was left in place.

Read the numbers as proportions. Absolute times, and to some extent the
ratios, depend on the processor, the compiler and the data. The
[community benchmarks](../benchmarks.md) show results from other machines.
