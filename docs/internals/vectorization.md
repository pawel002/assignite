# Vectorization and memory

The other pages explain how the solvers avoid work. This one is about doing
the remaining work quickly: how the hot loops use SIMD instructions, how
data is laid out for the cache, and what this means for rounding and
threads.

## Packs

All vectorized code is written in terms of one small type, `Pack<T>`, which
holds eight numbers. `simd.h` defines it together with a handful of
operations: load, store, broadcast, arithmetic, element-wise minimum and
maximum, and the minimum of a pack.

GCC and Clang provide vector types as a language extension. With Clang,
`Pack<T>` is one of those, eight entries wide, and the compiler splits it over
the registers of the target. GCC only does this well for additions and
multiplications. It turns a minimum or a select on a vector wider than a
register into one scalar operation per entry. For GCC, `Pack<T>` is therefore
an array of register-sized vectors: four vectors of two doubles on ARM and on
x86-64 without extensions. Other compilers use the same array with single
numbers as its elements and leave vectorization to the optimizer. There are no
intrinsics and no assembly.

**Why eight** when a register holds two? A minimum has a latency of a few
cycles, but the processor can start several of them per cycle. With a single
register, each minimum would have to wait for the previous one. Four
independent registers keep the processor busy. Larger packs brought no
further gain, since the final minimum over the lanes of a pack takes longer.
Eight also measured best on x86-64 (AMD EPYC 9334), where 4 was slower on
some inputs and 16 on most.

The wheels are built without processor-specific flags, so they run on every
machine of the platform. On x86-64 this means SSE2 and not AVX. Building
from source with other compiler flags changes this, and the code adapts
without modification.

| Linear assignment | Vectorized | Scalar | Ratio |
|---|---|---|---|
| Uniform, 256 × 256 | 0.076 ms | 0.108 ms | 1.4 |
| Uniform, 1024 × 1024 | 1.17 ms | 1.95 ms | 1.7 |
| Uniform, 4096 × 4096 | 21.6 ms | 32.9 ms | 1.5 |
| Distances, 1024 × 1024 | 4.5 ms | 9.4 ms | 2.1 |
| Offsets, 1024 × 1024 | 6.3 ms | 12.9 ms | 2.0 |

The scalar column uses the array version with automatic vectorization
turned off. Two lanes per register limit the ratio to about two. Compare
this with the shortlists, which make the 4096 × 4096 problem almost seven
times faster on their own. Vectorization is worth having, but skipping work
matters more.

The Linux wheels are built with GCC, where the form of the pack matters most.
The next table compares a single vector of eight doubles with four vectors of
two, using GCC 14 on an AMD EPYC 9334.

| Linear assignment | One wide vector | Register-sized vectors |
|---|---|---|
| Uniform, 256 × 256 | 0.60 ms | 0.21 ms |
| Uniform, 1024 × 1024 | 8.8 ms | 3.5 ms |
| Uniform, 4096 × 4096 | 221 ms | 59 ms |
| Distances, 1024 × 1024 | 61 ms | 14 ms |
| Offsets, 1024 × 1024 | 63 ms | 17 ms |

## No leftovers

A loop over packs usually needs a second, scalar loop for the last few
entries. The linear assignment solver avoids this by padding every row to a
multiple of eight with $+\infty$. Padding entries can never be a minimum, so
no loop has to know about them.

If the number of columns is already a multiple of eight, the solver reads
the caller's matrix in place. Otherwise it makes a padded copy. Tall
matrices and maximization need a copy as well, to transpose or negate the
costs.

## Infinity instead of conditions

Padding is one example of a more general trick. Conditions inside a
vectorized loop are expensive, and special values can often take their
place.

| Value | Stands for | Effect |
|---|---|---|
| Cost $+\infty$ | Padding, or a pair that the caller forbids | Never a minimum |
| Price $-\infty$ | A column that the search has visited | Its reduced cost becomes $+\infty$ |
| Penalty $+\infty$ or $0$ | An assigned or an unassigned column | The minimum of distance plus penalty is the closest unassigned column |
| Bound $-\infty$ | A shortlist that has not been built | The bound rules nothing out, so the list is built first |

The arithmetic needs care, because $\infty - \infty$ is not a number (NaN).
Forbidden pairs do not cause it. A cost of $-\infty$ is rejected at the start.
A column whose price would become $+\infty$ has no finite cost at all, and a
square problem with such a column is reported as infeasible.

Finite costs near the largest number can still cause it, because their
differences overflow. On ARM, a vector minimum skips NaN. On x86-64 and with
other compilers, `min(a, b)` returns `b` if either value is NaN. The kernels
therefore pass the running minimum as `b`, so NaN never replaces it. Such
problems may not be solved correctly, but the search still ends.

This also rules out compiler options such as `-ffast-math`, which assume
that infinities do not exist.

## Finding a minimum and its position

Most loops look for a minimum and need to know where it is. Tracking both in
the same loop doubles the work. There are three ways around it:

**Value first, position later.** One pass finds the minimum. The position
follows from a second, short search for that value. The solver does this for
row minima, and for the closest column in the shortest path search.
Minima per pack narrow the search down to eight entries.

**No branch at the end.** Inside a pack, the position of a value is
unpredictable. A loop that stops at the first match would often be
mispredicted, so `find_lane` always compares all eight.

**Indices as wide as the values.** Column reduction has to track the
position, since each column has its own minimum. The comparison of two packs
yields a mask with one lane per value. If the indices have the same width as
the costs, 64 bits for `double` and 32 bits for `float`, the mask can select
them without conversion:

```{literalinclude} ../../assignite/_core/simd.h
:language: cpp
:start-at: "// Updates running minima and the owners"
:end-before: "#else  // A pack as an array of parts."
```

## Working with the cache

Once a matrix no longer fits into the cache, loading it takes longer than
computing with it. The solvers follow a few simple rules:

- **Go along rows.** Matrices are stored by rows. The column reduction finds
  the minimum of every column, but it does so row by row, updating all
  columns at once.
- **Do everything while a row is at hand.** A warm start needs two passes
  over each row. They run one after the other, not one after the whole
  matrix. `faq_step` computes three inner products in one loop.
- **Keep small summaries.** Minima per pack, shortlists and row bounds are
  compact and stay in the cache. They decide which parts of a large matrix
  are worth loading.

(transposing-without-cache-conflicts)=
### Transposing without cache conflicts

Tall matrices are transposed into a new array in tiles of 32 × 32 entries,
so that both the reads and the writes stay within a few cache lines. For
some sizes this alone does not help. If a row of the new array is a large
power of two long, the 32 rows of a tile start at addresses whose lower bits
are all equal. The cache uses these bits to choose a location, so the rows
keep evicting each other.

If a row has a multiple of 512 entries, the solver makes it 32 entries
longer. Neighboring rows then use different parts of the cache.

| Shape | With the longer rows | Without |
|---|---|---|
| 4096 × 2048 | 7.4 ms | 35.2 ms |
| 2048 × 1024 | 1.7 ms | 9.0 ms |

These are times for the whole solve. With 4088 instead of 4096 rows the
problem does not occur in the first place.

## Rounding

The solvers use ordinary floating-point arithmetic, `double` or, for
`float32` cost matrices, `float`. Some techniques depend on how it rounds:

- **Rounding preserves order.** If $a \le b$, then the rounded result of
  $a - c$ is at most that of $b - c$. This is why the bounds of the
  shortlists remain valid.
- **Equal operations give equal results.** The solver recovers the path of a
  search by repeating a computation and comparing for equality. It uses the
  same operands in the same order.
- **Sums depend on the order of their terms.** By default compilers may not
  reorder them. One loop is exempt: the inner products of the line search in
  FAQ, where Clang may use several partial sums. A slightly different step
  size is harmless in a heuristic.

The linear solver is deterministic. The same build returns the same
assignment whenever it gets the same input. FAQ and the alternating algorithm
also depend on the BLAS library that NumPy uses. A different library, or a
different number of threads in it, can change the last bits of a product and
with them the outcome of a tie.

## Threads

A single linear assignment problem runs on one thread. The solver
alternates between short scans, each of which depends on the one before.
Handing such small pieces of work to other threads would take longer than
doing them.

The bindings release the GIL while a kernel runs, so a program can solve
independent problems in several Python threads. Linear problems with up to 256
entries keep it. They finish within about two microseconds, too soon for
other threads to gain from it. The kernels share no state.
Within a single quadratic problem, brute force and branch and bound spread
their tree over the available processors, and BLAS may parallelize the
matrix products of the heuristics.
