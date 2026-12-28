// Quadratic assignment problem (Koopmans-Beckmann form):
//
//     minimize  f(perm) = sum_{i,j} A[i,j] * B[perm[i], perm[j]] + sum_i L[i, perm[i]]
//
// over permutations of 0..n-1. The optional linear term L carries the contribution of fixed
// ("seeded") pairs. Matrices are dense, row-major, n x n. Maximization is handled by the caller
// (negating B and L).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#include "simd.h"

namespace assignite::qap {

struct Problem {
    int64_t n;
    const double* A;
    const double* B;
    const double* L;  // may be null

    double a(int64_t i, int64_t j) const { return A[i * n + j]; }
    double b(int64_t i, int64_t j) const { return B[i * n + j]; }
    double linear(int64_t i, int64_t v) const { return L ? L[i * n + v] : 0.0; }
};

inline double objective(const Problem& problem, const int64_t* perm)
{
    double total = 0;
    for (int64_t i = 0; i < problem.n; ++i) {
        total += problem.linear(i, perm[i]);
        for (int64_t j = 0; j < problem.n; ++j) total += problem.a(i, j) * problem.b(perm[i], perm[j]);
    }
    return total;
}

// ---------------------------------------------------------------------------------------------
// Exact search: brute force and branch and bound
// ---------------------------------------------------------------------------------------------

// Smallest of `count` values (+inf if none), vectorized.
inline double min_of(const double* values, int64_t count)
{
    simd::Pack<double> smallest = simd::broadcast(std::numeric_limits<double>::infinity());
    int64_t i = 0;
    for (; i + simd::lanes <= count; i += simd::lanes) smallest = simd::min(smallest, simd::load(values + i));
    double result = simd::reduce_min(smallest);
    for (; i < count; ++i) result = std::min(result, values[i]);
    return result;
}

// Shortest augmenting paths for the tiny assignment problems inside the branch and bound, where
// setting up the general solver would dominate. Keeps its workspace between calls.
class SmallAssignment {
public:
    explicit SmallAssignment(int64_t max_size)
        : row_price_(max_size),
          col_of_(max_size),
          row_of_(max_size),
          col_price_(stride(max_size)),
          distance_(stride(max_size)),
          previous_(stride(max_size))
    {
    }

    // Rows of costs are padded with +inf to whole packs.
    static int64_t stride(int64_t size) { return (size + simd::lanes - 1) / simd::lanes * simd::lanes; }

    // Finds optimal prices: cost[i][j] >= row_price(i) + col_price(j), with equality in the
    // optimal assignment, whose cost is the sum of all prices. That sum grows with every step;
    // the search stops early once it reaches `limit`. Returns the sum.
    double solve(const double* cost, int64_t size, double limit)
    {
        cost_ = cost;
        stride_ = stride(size);
        double total = 0;

        // Row reduction, then column reduction.
        std::fill_n(distance_.begin(), stride_, infinity);
        for (int64_t i = 0; i < size; ++i) {
            row_price_[i] = min_of(row(i), size);
            total += row_price_[i];
            const Pack price = simd::broadcast(row_price_[i]);
            for (int64_t j = 0; j < stride_; j += simd::lanes) {
                simd::update_min(simd::load(row(i) + j) - price, i, &distance_[j], &previous_[j]);
            }
        }
        std::fill_n(col_of_.begin(), size, -1);
        for (int64_t j = 0; j < size; ++j) {
            total += distance_[j];
            col_price_[j] = distance_[j];
            const int64_t cheapest = previous_[j];
            row_of_[j] = col_of_[cheapest] < 0 ? cheapest : -1;
            if (row_of_[j] >= 0) col_of_[cheapest] = j;
        }
        for (int64_t i = 0; i < size && total < limit; ++i) {
            if (col_of_[i] < 0) total += augment(i);
        }
        return total;
    }

    double row_price(int64_t i) const { return row_price_[i]; }
    double col_price(int64_t j) const { return col_price_[j]; }

private:
    using Pack = simd::Pack<double>;

    static constexpr double infinity = std::numeric_limits<double>::infinity();

    const double* row(int64_t i) const { return cost_ + i * stride_; }

    // Assigns row `start` along a shortest path; returns the path's length.
    double augment(int64_t start)
    {
        std::fill_n(distance_.begin(), stride_, infinity);
        scanned_.clear();
        relax(start, 0);
        int64_t col = 0;
        double closest;
        while (true) {
            closest = infinity;
            for (int64_t j = 0; j < stride_; j += simd::lanes) {
                const double smallest = simd::reduce_min(simd::load(&distance_[j]));
                if (smallest < closest) {
                    closest = smallest;
                    col = j;
                }
            }
            col += simd::find_lane(&distance_[col], closest);
            if (row_of_[col] < 0) break;
            scanned_.push_back({col, closest, col_price_[col]});
            distance_[col] = infinity;
            col_price_[col] = -infinity;  // drops out of the following relaxations
            relax(row_of_[col], closest);
        }

        row_price_[start] += closest;
        for (const auto& [j, distance, price] : scanned_) {
            row_price_[row_of_[j]] += closest - distance;
            col_price_[j] = price - (closest - distance);
        }
        while (true) {
            const int64_t i = previous_[col];
            row_of_[col] = i;
            std::swap(col, col_of_[i]);
            if (i == start) return closest;
        }
    }

    void relax(int64_t i, double distance)
    {
        const Pack base = simd::broadcast(distance - row_price_[i]);
        for (int64_t j = 0; j < stride_; j += simd::lanes) {
            simd::update_min(simd::load(row(i) + j) - simd::load(&col_price_[j]) + base, i, &distance_[j],
                             &previous_[j]);
        }
    }

    struct Scanned {
        int64_t col;
        double distance, price;
    };

    const double* cost_ = nullptr;
    int64_t stride_ = 0;
    std::vector<double> row_price_;
    std::vector<int64_t> col_of_, row_of_;
    std::vector<double> col_price_, distance_;  // padded to whole packs
    std::vector<int64_t> previous_;             // the row that reached each column
    std::vector<Scanned> scanned_;
};

// Finds relabelings of the values that change neither B nor the linear term, such as reflections
// of a grid: B[g[u]][g[v]] = B[u][v] and L[i][g[v]] = L[i][v]. Applying one to a permutation
// keeps its objective. The search is limited, so it may miss some.
class SymmetryFinder {
public:
    explicit SymmetryFinder(const Problem& problem) : problem_(problem), n_(problem.n), image_(n_), used_(n_, 0)
    {
        for (int64_t v = 0; v < n_; ++v) signatures_.push_back(signature(v));
    }

    // All symmetries found except the identity, one after another.
    std::vector<int64_t> find()
    {
        extend(0);
        return found_;
    }

private:
    static constexpr int64_t max_symmetries = 2000, max_steps = 200000;

    // Equal for values that a symmetry can exchange.
    std::vector<double> signature(int64_t v) const
    {
        std::vector<double> out, in, result{problem_.b(v, v)};
        for (int64_t u = 0; u < n_; ++u) {
            out.push_back(problem_.b(v, u));
            in.push_back(problem_.b(u, v));
            result.push_back(problem_.linear(u, v));
        }
        std::sort(out.begin(), out.end());
        std::sort(in.begin(), in.end());
        result.insert(result.end(), out.begin(), out.end());
        result.insert(result.end(), in.begin(), in.end());
        return result;
    }

    // Tries every image of value v that agrees with the images of the smaller values.
    void extend(int64_t v)
    {
        if (static_cast<int64_t>(found_.size()) >= max_symmetries * n_ || steps_ > max_steps) return;
        if (v == n_) {
            bool identity = true;
            for (int64_t u = 0; u < n_; ++u) identity &= image_[u] == u;
            if (!identity) found_.insert(found_.end(), image_.begin(), image_.end());
            return;
        }
        for (int64_t w = 0; w < n_; ++w) {
            if (used_[w] || signatures_[w] != signatures_[v] || !consistent(v, w)) continue;
            image_[v] = w;
            used_[w] = 1;
            extend(v + 1);
            used_[w] = 0;
        }
    }

    bool consistent(int64_t v, int64_t w)
    {
        for (int64_t u = 0; u < v; ++u) {
            ++steps_;
            if (problem_.b(u, v) != problem_.b(image_[u], w) || problem_.b(v, u) != problem_.b(w, image_[u]))
                return false;
        }
        return true;
    }

    const Problem& problem_;
    int64_t n_;
    int64_t steps_ = 0;
    std::vector<std::vector<double>> signatures_;
    std::vector<int64_t> image_, found_;
    std::vector<char> used_;
};

// The best solution found so far, shared by the threads of a branch and bound.
class SharedIncumbent {
public:
    explicit SharedIncumbent(double value) : value_(value) {}

    double value() const { return value_.load(std::memory_order_relaxed); }

    void offer(double value)
    {
        double current = value_.load(std::memory_order_relaxed);
        while (value < current && !value_.compare_exchange_weak(current, value, std::memory_order_relaxed)) {
        }
    }

private:
    std::atomic<double> value_;
};

// Interactions among the last four positions, for the four values that end up there arranged in
// all 24 ways, in lexicographic order. They do not depend on the rest of the permutation, so for
// small problems they are tabulated for every set of four values. A node with four positions
// left then scores its 24 permutations with a few additions each.
class TailScores {
public:
    static constexpr int size = 4, arrangements = 24;

    explicit TailScores(const Problem& problem) : problem_(problem)
    {
        std::array<int, size> order{0, 1, 2, 3};
        for (std::array<int, size>& arrangement : orders_) {
            arrangement = order;
            std::next_permutation(order.begin(), order.end());
        }

        const int64_t n = problem.n;
        if (n < size || n > max_tabulated) return;
        for (int64_t v = 0; v < n; ++v) {
            int64_t count = 1;
            for (int k = 0; k < size; ++k) {
                count = count * (v - k) / (k + 1);
                choose_[v][k] = count;
            }
        }
        const int64_t last[] = {n - 4, n - 3, n - 2, n - 1};
        table_.resize(index(last) + arrangements);
        for (int64_t d = 3; d < n; ++d) {
            for (int64_t c = 2; c < d; ++c) {
                for (int64_t b = 1; b < c; ++b) {
                    for (int64_t a = 0; a < b; ++a) {
                        const int64_t values[] = {a, b, c, d};
                        compute(values, &table_[index(values)]);
                    }
                }
            }
        }
    }

    // The 24 scores for four increasing values; `scratch` holds them if they are not tabulated.
    const double* get(const int64_t* values, double* scratch) const
    {
        if (!table_.empty()) return &table_[index(values)];
        compute(values, scratch);
        return scratch;
    }

    const std::array<int, size>& order(int64_t arrangement) const { return orders_[arrangement]; }

private:
    // The table has n choose 4 entries of 192 bytes: 2 MB at this size.
    static constexpr int64_t max_tabulated = 24;

    // Numbers the sets of four values (the combinatorial number system).
    int64_t index(const int64_t* values) const
    {
        int64_t rank = 0;
        for (int k = 0; k < size; ++k) rank += choose_[values[k]][k];
        return rank * arrangements;
    }

    void compute(const int64_t* values, double* scores) const
    {
        const int64_t first = problem_.n - size;
        for (int i = 0; i < arrangements; ++i) {
            double score = 0;
            for (int p = 0; p < size; ++p) {
                const int64_t v = values[orders_[i][p]];
                for (int q = 0; q < size; ++q) {
                    score += problem_.a(first + p, first + q) * problem_.b(v, values[orders_[i][q]]);
                }
            }
            scores[i] = score;
        }
    }

    const Problem& problem_;
    int64_t choose_[max_tabulated][size];  // choose_[v][k] = v choose k + 1
    std::array<std::array<int, size>, arrangements> orders_;
    std::vector<double> table_;
};

// Depth-first search over the positions 0, 1, ..., n-1, in order. Each node keeps
//
//     W[p][v] = linear cost of putting value v at remaining position p, given the placed ones,
//
// so placing a value costs O(1) and a child's W costs O(r^2) for r remaining positions.
//
// `enumerate` visits every permutation; summed over the tree that is about 2e * n! operations,
// i.e. constant work per permutation. `branch` prunes subtrees with the Gilmore-Lawler bound:
//
//     cost of value v at position p >= W[p][v] + A[p][p] B[v][v] + min_scalar_product(A[p, .], B[v, .])
//
// over the remaining positions and values (the minimal scalar product pairs A's row sorted
// ascending with B's row sorted descending), and the bound is the optimal linear assignment
// over those costs.
class TreeSearch {
public:
    // `symmetries` holds relabelings of the values, n entries each (see SymmetryFinder).
    TreeSearch(const Problem& problem, const TailScores& tail_scores, SharedIncumbent* shared = nullptr,
               const std::vector<int64_t>& symmetries = {})
        : problem_(problem),
          tail_scores_(tail_scores),
          n_(problem.n),
          shared_(shared),
          weights_(n_ + 1),
          values_(n_ + 1),
          to_value_(n_),
          from_value_(n_),
          perm_(n_),
          best_perm_(n_),
          assignment_(n_),
          symmetries_(symmetries),
          active_(n_ + 1)
    {
        for (int64_t depth = 0; depth <= n_; ++depth) {
            const int64_t remaining = n_ - depth;
            weights_[depth].resize(remaining * remaining);
            values_[depth].resize(remaining);
        }
        for (size_t start = 0; start < symmetries_.size(); start += n_)
            active_[0].push_back(static_cast<int64_t>(start));
    }

    // Starts from a known solution, so only strictly better ones are reported.
    void set_incumbent(const int64_t* perm, double value)
    {
        best_value_ = value;
        best_perm_.assign(perm, perm + n_);
    }

    // Visits every permutation that starts with `prefix`.
    void enumerate_from(const std::vector<int64_t>& prefix)
    {
        best_value_ = std::numeric_limits<double>::infinity();
        // Two statements on purpose: descend_prefix sets prefix_partial_, and the order in
        // which function arguments are evaluated is unspecified (GCC and MSVC go right to left).
        const int64_t depth = descend_prefix(prefix);
        enumerate(depth, prefix_partial_);
    }

    // The caller has already checked the bound for this prefix.
    void branch_from(const std::vector<int64_t>& prefix)
    {
        prepare_bounds();
        const int64_t depth = descend_prefix(prefix);
        for (int64_t d = 0; d < depth; ++d) keep_symmetries_fixing(d, prefix[d]);
        nodes_ = 0;
        std::vector<double> next_bounds(n_);
        lower_bound(depth, prefix_partial_, next_bounds.data());
        branch(depth, prefix_partial_, next_bounds.data());
    }

    // True if a symmetry maps `prefix` to one that is searched instead.
    bool is_redundant(const std::vector<int64_t>& prefix)
    {
        for (int64_t depth = 0; depth < static_cast<int64_t>(prefix.size()); ++depth) {
            if (is_redundant(depth, prefix[depth])) return true;
            keep_symmetries_fixing(depth, prefix[depth]);
        }
        return false;
    }

    // Lower bound on every permutation that starts with `prefix`.
    double prefix_bound(const std::vector<int64_t>& prefix)
    {
        prepare_bounds();
        const int64_t depth = descend_prefix(prefix);
        std::vector<double> next_bounds(n_);
        return lower_bound(depth, prefix_partial_, next_bounds.data());
    }

    double best_value() const { return best_value_; }
    const std::vector<int64_t>& best_perm() const { return best_perm_; }
    int64_t nodes() const { return nodes_; }

private:
    // Below this many remaining positions, enumerating is cheaper than bounding.
    static constexpr int64_t enumerate_below = 7;

    double incumbent() const { return shared_ ? std::min(best_value_, shared_->value()) : best_value_; }

    // Even a one-unit improvement can be tiny relative to the incumbent.
    bool can_improve(double bound) const { return bound < incumbent(); }

    // Builds the root W = L and walks down `prefix`; returns the depth reached.
    int64_t descend_prefix(const std::vector<int64_t>& prefix)
    {
        std::vector<double>& root = weights_[0];
        for (int64_t p = 0; p < n_; ++p) {
            for (int64_t v = 0; v < n_; ++v) root[p * n_ + v] = problem_.linear(p, v);
        }
        for (int64_t v = 0; v < n_; ++v) values_[0][v] = v;

        prefix_partial_ = 0;
        for (int64_t depth = 0; depth < static_cast<int64_t>(prefix.size()); ++depth) {
            const std::vector<int64_t>& values = values_[depth];
            const int64_t choice = std::find(values.begin(), values.end(), prefix[depth]) - values.begin();
            prefix_partial_ += place(depth, choice);
        }
        return static_cast<int64_t>(prefix.size());
    }

    // Places value values_[depth][choice] at position `depth`, builds the child's W and
    // returns the increase of the objective.
    double place(int64_t depth, int64_t choice)
    {
        const int64_t remaining = n_ - depth;
        const int64_t child_size = remaining - 1;
        const int64_t position = depth;
        const std::vector<int64_t>& values = values_[depth];
        const int64_t value = values[choice];
        perm_[position] = value;

        // The child's values, and how each of them interacts with the chosen one.
        std::vector<int64_t>& child_values = values_[depth + 1];
        double* to_value = to_value_.data();
        double* from_value = from_value_.data();
        for (int64_t k = 0; k < child_size; ++k) {
            const int64_t u = values[k < choice ? k : k + 1];
            child_values[k] = u;
            to_value[k] = problem_.b(u, value);
            from_value[k] = problem_.b(value, u);
        }

        const std::vector<double>& weights = weights_[depth];
        std::vector<double>& child = weights_[depth + 1];
        for (int64_t i = 0; i < child_size; ++i) {
            const int64_t p = position + 1 + i;
            const double a_out = problem_.a(p, position), a_in = problem_.a(position, p);
            const double* parent_row = &weights[(i + 1) * remaining];
            double* child_row = &child[i * child_size];
            for (int64_t k = 0; k < choice; ++k) {
                child_row[k] = parent_row[k] + a_out * to_value[k] + a_in * from_value[k];
            }
            for (int64_t k = choice; k < child_size; ++k) {
                child_row[k] = parent_row[k + 1] + a_out * to_value[k] + a_in * from_value[k];
            }
        }
        return weights[choice] + problem_.a(position, position) * problem_.b(value, value);
    }

    void enumerate(int64_t depth, double partial)
    {
        const int64_t remaining = n_ - depth;
        const int64_t* values = values_[depth].data();
        const double* weights = weights_[depth].data();
        switch (remaining) {
            case 0:
                if (partial < incumbent()) record(partial);
                return;
            case 4:
                return finish_last_four(depth, partial, values, weights);
            case 5:
                return enumerate_tail<5>(depth, partial, values, weights);
            case 6:
                return enumerate_tail<6>(depth, partial, values, weights);
        }
        for (int64_t choice = 0; choice < remaining; ++choice) {
            const double increase = place(depth, choice);
            enumerate(depth + 1, partial + increase);
        }
    }

    // Fixed-size children keep the hot bottom levels of the tree on the
    // stack and let the compiler unroll the interaction updates in place().
    template <int N>
    void enumerate_tail(int64_t p, double partial, const int64_t* values, const double* weights)
    {
        constexpr int size = N - 1;
        for (int choice = 0; choice < N; ++choice) {
            const int64_t x = values[choice];
            int64_t child[size];
            double to[size], from[size], costs[size * size];
            for (int j = 0; j < size; ++j) {
                child[j] = values[j + (j >= choice)];
                to[j] = problem_.b(child[j], x);
                from[j] = problem_.b(x, child[j]);
            }
            for (int i = 0; i < size; ++i) {
                const double a_out = problem_.a(p + i + 1, p), a_in = problem_.a(p, p + i + 1);
                const double* row = weights + (i + 1) * N;
                for (int j = 0; j < size; ++j) {
                    costs[i * size + j] = row[j + (j >= choice)] + a_out * to[j] + a_in * from[j];
                }
            }
            perm_[p] = x;
            const double increase = weights[choice] + problem_.a(p, p) * problem_.b(x, x);
            if constexpr (size == TailScores::size) {
                finish_last_four(p + 1, partial + increase, child, costs);
            } else {
                enumerate_tail<size>(p + 1, partial + increase, child, costs);
            }
        }
    }

    // Scores all 24 arrangements of the last four values. `w` is their 4 x 4 linear cost.
    void finish_last_four(int64_t p, double partial, const int64_t* values, const double* w)
    {
        // Lexicographic order: each pair for the first two positions, with both orders of the rest.
        constexpr int pairs[12][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 1, 2}, {1, 0, 2, 3},
                                      {1, 2, 0, 3}, {1, 3, 0, 2}, {2, 0, 1, 3}, {2, 1, 0, 3},
                                      {2, 3, 0, 1}, {3, 0, 1, 2}, {3, 1, 0, 2}, {3, 2, 0, 1}};
        double scratch[TailScores::arrangements], scores[TailScores::arrangements];
        const double* interactions = tail_scores_.get(values, scratch);
        for (int k = 0; k < 12; ++k) {
            const auto [a, b, c, d] = pairs[k];
            const double first_two = partial + w[a] + w[4 + b];
            scores[2 * k] = first_two + (w[8 + c] + w[12 + d]) + interactions[2 * k];
            scores[2 * k + 1] = first_two + (w[8 + d] + w[12 + c]) + interactions[2 * k + 1];
        }
        const double best = min_of(scores, TailScores::arrangements);
        if (!(best < incumbent())) return;

        const auto& order = tail_scores_.order(std::find(scores, scores + TailScores::arrangements, best) - scores);
        for (int k = 0; k < TailScores::size; ++k) perm_[p + k] = values[order[k]];
        record(best);
    }

    void record(double value)
    {
        best_value_ = value;
        best_perm_ = perm_;
        if (shared_) shared_->offer(value);
    }

    struct Child {
        double bound;
        int64_t choice;
    };

    // `next_bounds[choice]` is a lower bound for placing that choice at `depth`, known from
    // bounding this node. It rules out many children before any work is spent on them.
    void branch(int64_t depth, double partial, const double* next_bounds)
    {
        const int64_t remaining = n_ - depth;
        ++nodes_;
        if (remaining < enumerate_below) {
            for (int64_t choice = 0; choice < remaining; ++choice) {
                if (!can_improve(next_bounds[choice]) || is_redundant(depth, values_[depth][choice])) continue;
                const double increase = place(depth, choice);
                enumerate(depth + 1, partial + increase);
            }
            return;
        }

        // Bound every child, then explore the promising ones best first.
        std::vector<Child> children;
        children.reserve(remaining);
        next_bounds_[depth + 1].resize(remaining * (remaining - 1));
        for (int64_t choice = 0; choice < remaining; ++choice) {
            if (!can_improve(next_bounds[choice]) || is_redundant(depth, values_[depth][choice])) continue;
            const double increase = place(depth, choice);
            const double bound = lower_bound(depth + 1, partial + increase, child_bounds(depth, choice));
            if (can_improve(bound)) children.push_back({bound, choice});
        }
        std::sort(children.begin(), children.end(), [](const Child& a, const Child& b) { return a.bound < b.bound; });

        for (const Child& child : children) {
            if (!can_improve(child.bound)) break;  // Later children have equal or higher bounds.
            const double increase = place(depth, child.choice);
            keep_symmetries_fixing(depth, perm_[depth]);
            branch(depth + 1, partial + increase, child_bounds(depth, child.choice));
        }
    }

    // Symmetries that fix every value placed so far map the subtrees of a node to each other. A
    // choice is skipped if one of them maps it to a smaller value. Following such steps always
    // ends at a choice that is not skipped and has the same best objective.
    bool is_redundant(int64_t depth, int64_t value) const
    {
        for (int64_t start : active_[depth]) {
            if (symmetries_[start + value] < value) return true;
        }
        return false;
    }

    void keep_symmetries_fixing(int64_t depth, int64_t value)
    {
        active_[depth + 1].clear();
        for (int64_t start : active_[depth]) {
            if (symmetries_[start + value] == value) active_[depth + 1].push_back(start);
        }
    }

    double* child_bounds(int64_t depth, int64_t choice)
    {
        return next_bounds_[depth + 1].data() + choice * (n_ - depth - 1);
    }

    // Sorted rows of A over the remaining positions depend only on the depth (the remaining
    // positions are always depth..n-1), so they are computed once.
    void prepare_bounds()
    {
        if (!sorted_a_rows_.empty()) return;
        sorted_a_rows_.resize(n_);
        for (int64_t depth = 0; depth + 1 < n_; ++depth) {
            const int64_t remaining = n_ - depth;
            std::vector<double>& rows = sorted_a_rows_[depth];
            rows.resize(remaining * (remaining - 1));
            for (int64_t i = 0; i < remaining; ++i) {
                double* row = &rows[i * (remaining - 1)];
                for (int64_t q = depth, k = 0; q < n_; ++q) {
                    if (q != depth + i) row[k++] = problem_.a(depth + i, q);
                }
                std::sort(row, row + remaining - 1);
            }
        }
        // Each row of B ordered by decreasing value, once; nodes filter it to the remaining values.
        b_order_.resize(n_ * n_);
        for (int64_t v = 0; v < n_; ++v) {
            int64_t* order = &b_order_[v * n_];
            for (int64_t u = 0; u < n_; ++u) order[u] = u;
            std::sort(order, order + n_, [&](int64_t x, int64_t y) { return problem_.b(v, x) > problem_.b(v, y); });
        }
        available_.assign(n_, 0);
        sorted_b_.resize((n_ + 1) * SmallAssignment::stride(n_));
        bound_costs_.resize(n_ * SmallAssignment::stride(n_));
        next_bounds_.resize(n_ + 1);
    }

    // Gilmore-Lawler bound on the total cost at a node at `depth` (W already built). If the node
    // can improve on the incumbent, `next_bounds` receives a bound for each choice at `depth`.
    double lower_bound(int64_t depth, double partial, double* next_bounds)
    {
        const int64_t remaining = n_ - depth;
        if (remaining == 0) return partial;
        const std::vector<int64_t>& values = values_[depth];
        if (remaining == 1) {
            next_bounds[0] =
                partial + (weights_[depth][0] + problem_.a(depth, depth) * problem_.b(values[0], values[0]));
            return next_bounds[0];
        }
        const int64_t others = remaining - 1;
        const int64_t stride = SmallAssignment::stride(remaining);

        // B's rows over the other remaining values, sorted descending: sorted_b_[rank][value].
        for (int64_t v : values) available_[v] = 1;
        for (int64_t j = 0; j < remaining; ++j) {
            const int64_t v = values[j];
            available_[v] = 0;
            // Without branches: unavailable values are overwritten by the next one.
            for (int64_t k = 0, rank = 0; k < n_; ++k) {
                const int64_t u = b_order_[v * n_ + k];
                sorted_b_[rank * stride + j] = problem_.b(v, u);
                rank += available_[u];
            }
            available_[v] = 1;
        }
        for (int64_t v : values) available_[v] = 0;

        const double* weights = weights_[depth].data();
        const double* a_rows = sorted_a_rows_[depth].data();
        for (int64_t i = 0; i < remaining; ++i) {
            const double a_pp = problem_.a(depth + i, depth + i);
            double* costs = &bound_costs_[i * stride];
            std::fill_n(costs, stride, std::numeric_limits<double>::infinity());
            for (int64_t j = 0; j < remaining; ++j) {
                costs[j] = weights[i * remaining + j] + a_pp * problem_.b(values[j], values[j]);
            }
            for (int64_t k = 0; k < others; ++k) {
                const auto a = simd::broadcast(a_rows[i * others + k]);
                for (int64_t j = 0; j < stride; j += simd::lanes) {
                    simd::store(costs + j, simd::load(costs + j) + a * simd::load(&sorted_b_[k * stride + j]));
                }
            }
        }

        const double bound = partial + assignment_.solve(bound_costs_.data(), remaining, incumbent() - partial);
        // Moving the first row to column j costs at least the reduced cost of that entry.
        for (int64_t j = 0; j < remaining; ++j) {
            next_bounds[j] = bound + (bound_costs_[j] - assignment_.row_price(0) - assignment_.col_price(j));
        }
        return bound;
    }

    const Problem& problem_;
    const TailScores& tail_scores_;
    int64_t n_;
    SharedIncumbent* shared_;
    std::vector<std::vector<double>> weights_;   // per depth: remaining x remaining
    std::vector<std::vector<int64_t>> values_;   // per depth: values still available
    std::vector<double> to_value_, from_value_;  // scratch: B[u, value] and B[value, u]
    std::vector<int64_t> perm_;
    std::vector<int64_t> best_perm_;
    double best_value_ = std::numeric_limits<double>::infinity();
    double prefix_partial_ = 0;
    int64_t nodes_ = 0;

    // Bounding data (branch and bound only).
    std::vector<std::vector<double>> sorted_a_rows_;  // per depth
    std::vector<int64_t> b_order_;
    std::vector<int8_t> available_;
    std::vector<double> sorted_b_, bound_costs_;
    SmallAssignment assignment_;
    std::vector<std::vector<double>> next_bounds_;  // per depth: one row for every child

    // Symmetries of the values (branch and bound only).
    std::vector<int64_t> symmetries_;
    std::vector<std::vector<int64_t>> active_;  // per depth: where those fixing all placed values start
};

// Prefixes of the first two positions, so threads get enough independent subtrees.
inline std::vector<std::vector<int64_t>> two_position_prefixes(int64_t n)
{
    std::vector<std::vector<int64_t>> prefixes;
    if (n <= 2) {
        prefixes.push_back({});
        return prefixes;
    }
    for (int64_t first = 0; first < n; ++first) {
        for (int64_t second = 0; second < n; ++second) {
            if (second != first) prefixes.push_back({first, second});
        }
    }
    return prefixes;
}

// Runs `work(search, task)` for tasks 0..num_tasks-1. Each thread works on its own copy of `prepared`.
template <typename Work>
void run_tasks(const TreeSearch& prepared, int64_t num_tasks, int num_threads, Work&& work)
{
    std::atomic<int64_t> next_task{0};
    auto worker = [&] {
        TreeSearch search = prepared;
        for (int64_t task = next_task++; task < num_tasks; task = next_task++) work(search, task);
    };
    num_threads = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(num_threads, num_tasks)));
    std::vector<std::thread> threads;
    for (int t = 1; t < num_threads; ++t) threads.emplace_back(worker);
    worker();
    for (std::thread& thread : threads) thread.join();
}

// Exact minimum over all n! permutations, split over threads by the first two positions.
// Ties are broken towards the lexicographically smallest permutation, so the result does not
// depend on the number of threads.
inline double brute_force(const Problem& problem, int64_t* best_perm, int num_threads)
{
    const std::vector<std::vector<int64_t>> prefixes = two_position_prefixes(problem.n);
    const int64_t num_tasks = static_cast<int64_t>(prefixes.size());
    std::vector<double> task_value(num_tasks);
    std::vector<std::vector<int64_t>> task_perm(num_tasks);

    const TailScores tail_scores(problem);
    run_tasks(TreeSearch(problem, tail_scores), num_tasks, num_threads, [&](TreeSearch& search, int64_t task) {
        search.enumerate_from(prefixes[task]);
        task_value[task] = search.best_value();
        task_perm[task] = search.best_perm();
    });

    // Tasks are in lexicographic order, so the first minimum is the smallest permutation.
    const int64_t best_task = std::min_element(task_value.begin(), task_value.end()) - task_value.begin();
    std::copy(task_perm[best_task].begin(), task_perm[best_task].end(), best_perm);
    return task_value[best_task];
}

// Exact minimum by branch and bound, starting from the solution in `best_perm` (e.g. from a
// heuristic), which is overwritten only by a strictly better one. Subtrees below the first two
// positions are explored in order of their bounds, in parallel, sharing the incumbent. Of the
// subtrees that `symmetries` of the values map to each other, only one is explored.
// Returns the optimum; `nodes` receives the number of branching nodes visited.
inline double branch_and_bound(const Problem& problem, const std::vector<int64_t>& symmetries, int64_t* best_perm,
                               int num_threads, int64_t& nodes)
{
    const int64_t n = problem.n;
    const double initial_value = objective(problem, best_perm);
    SharedIncumbent incumbent(initial_value);

    const TailScores tail_scores(problem);
    const auto prefixes = two_position_prefixes(n);
    std::vector<std::pair<double, int64_t>> order;
    TreeSearch prepared(problem, tail_scores, &incumbent, symmetries);
    for (int64_t task = 0; task < static_cast<int64_t>(prefixes.size()); ++task) {
        if (prepared.is_redundant(prefixes[task])) continue;
        const double bound = prepared.prefix_bound(prefixes[task]);
        if (bound < initial_value) order.emplace_back(bound, task);
    }
    nodes = 0;
    if (order.empty()) return initial_value;
    std::sort(order.begin(), order.end());
    const int64_t num_tasks = static_cast<int64_t>(order.size());
    std::vector<double> task_value(num_tasks, std::numeric_limits<double>::infinity());
    std::vector<std::vector<int64_t>> task_perm(num_tasks);
    std::vector<int64_t> task_nodes(num_tasks, 0);

    run_tasks(prepared, num_tasks, num_threads, [&](TreeSearch& search, int64_t task) {
        const auto [bound, prefix] = order[task];
        if (bound >= incumbent.value()) return;
        search.set_incumbent(best_perm, initial_value);
        search.branch_from(prefixes[prefix]);
        task_nodes[task] = search.nodes();
        if (search.best_value() < initial_value) {
            task_value[task] = search.best_value();
            task_perm[task] = search.best_perm();
        }
    });

    for (int64_t count : task_nodes) nodes += count;
    const int64_t best_task = std::min_element(task_value.begin(), task_value.end()) - task_value.begin();
    if (task_value[best_task] < initial_value) {
        std::copy(task_perm[best_task].begin(), task_perm[best_task].end(), best_perm);
        return task_value[best_task];
    }
    return initial_value;
}

// ---------------------------------------------------------------------------------------------
// 2-exchange local search
// ---------------------------------------------------------------------------------------------

// Best-improvement local search over swaps of two positions.
//
// delta(i, j) is the change of the objective when positions i and j exchange their values
// u = perm[i] and v = perm[j]. With the gradient at the current permutation,
//
//     G[i][v] = sum_k A[i][k] B[v][perm[k]] + A[k][i] B[perm[k]][v]  (+ L[i][v]),
//
// it is  G[i][v] - G[i][u] + G[j][u] - G[j][v]
//        + (A[i][i] + A[j][j] - A[i][j] - A[j][i]) (B[u][u] + B[v][v] - B[u][v] - B[v][u]).
//
// The caller computes G with matrix products and gets back up to `max_moves` swaps, after which
// it calls again with a new G. In between, a move changes all other pairs by a term that factors
// through four vectors (Taillard 1991):
//
//     delta(i, j) += (x[i] - x[j]) (y[i] - y[j]) + (z[i] - z[j]) (w[i] - w[j])
//
// Updating all pairs after every move would be limited by memory bandwidth. Each row instead
// keeps a lower bound on its smallest entry, and catches up on the moves it missed only when the
// bound says that it may contain the best swap. This does not change which swaps are made.
class LocalSearch {
public:
    // `At` and `Bt` are the transposes of the problem's matrices, or the same pointers if both
    // matrices are symmetric.
    LocalSearch(const Problem& problem, const double* At, const double* Bt, const double* gradient, int64_t* perm)
        : n_(problem.n),
          A_(problem.A),
          B_(problem.B),
          At_(At),
          Bt_(Bt),
          symmetric_(At == problem.A && Bt == problem.B),
          gradient_(gradient),
          perm_(perm),
          delta_(n_ * n_),
          own_gradient_(n_),
          row_bound_(n_),
          moves_seen_(n_, 0)
    {
        for (int64_t i = 0; i < n_; ++i) own_gradient_[i] = gradient_[i * n_ + perm_[i]];
        initialize_deltas();
    }

    // Swaps the best pair until no swap lowers the objective by more than `tolerance`, at most
    // `max_moves` times. Returns the number of swaps.
    int64_t run(int64_t max_moves, double tolerance)
    {
        moves_.reserve(max_moves);
        while (num_moves() < max_moves) {
            const int64_t r = best_row();
            if (!(row_bound_[r] < -tolerance)) break;
            const double* row = &delta_[r * n_];
            swap(r, std::find(row + r + 1, row + n_, row_bound_[r]) - row);
        }
        return num_moves();
    }

private:
    struct Move {
        int64_t r, s;
        std::vector<double> x, y, z, w;        // by position: factors of the update of delta
        std::vector<double> b_out, b_in;       // by value: G[i][v] += z[i] b_in[v] + x[i] b_out[v]
        std::vector<double> delta_r, delta_s;  // new deltas of the pairs containing r or s
    };

    int64_t num_moves() const { return static_cast<int64_t>(moves_.size()); }

    void initialize_deltas()
    {
        // G[i][perm[j]] everywhere, then its transpose is added to the upper triangle in tiles.
        for (int64_t i = 0; i < n_; ++i) {
            for (int64_t j = 0; j < n_; ++j) delta_[i * n_ + j] = gradient_[i * n_ + perm_[j]];
        }
        constexpr int64_t tile = 32;
        for (int64_t i_start = 0; i_start < n_; i_start += tile) {
            const int64_t i_end = std::min(i_start + tile, n_);
            for (int64_t j_start = i_start; j_start < n_; j_start += tile) {
                const int64_t j_end = std::min(j_start + tile, n_);
                for (int64_t i = i_start; i < i_end; ++i) {
                    for (int64_t j = std::max(j_start, i + 1); j < j_end; ++j) delta_[i * n_ + j] += delta_[j * n_ + i];
                }
            }
        }
        for (int64_t i = 0; i < n_; ++i) {
            double* row = &delta_[i * n_];
            for (int64_t j = i + 1; j < n_; ++j) row[j] += second_order(i, j) - own_gradient_[i] - own_gradient_[j];
            row_bound_[i] = min_of(row + i + 1, n_ - i - 1);
        }
    }

    double second_order(int64_t i, int64_t j) const
    {
        const int64_t u = perm_[i], v = perm_[j];
        return (A_[i * n_ + i] + A_[j * n_ + j] - A_[i * n_ + j] - At_[i * n_ + j]) *
               (B_[u * n_ + u] + B_[v * n_ + v] - B_[u * n_ + v] - Bt_[u * n_ + v]);
    }

    // The row that contains the smallest delta. Only rows whose bound competes are updated.
    int64_t best_row()
    {
        double best = std::numeric_limits<double>::infinity();
        for (int64_t i = 0; i < n_; ++i) {
            if (moves_seen_[i] == num_moves()) best = std::min(best, row_bound_[i]);
        }
        for (int64_t i = 0; i < n_; ++i) {
            if (row_bound_[i] > best || moves_seen_[i] == num_moves()) continue;
            catch_up(i);
            best = std::min(best, row_bound_[i]);
        }
        return std::find(row_bound_.begin(), row_bound_.end(), best) - row_bound_.begin();
    }

    void catch_up(int64_t i)
    {
        double* row = &delta_[i * n_];
        for (; moves_seen_[i] < num_moves(); ++moves_seen_[i]) {
            const Move& move = moves_[moves_seen_[i]];
            const double *x = move.x.data(), *y = move.y.data(), *z = move.z.data(), *w = move.w.data();
            const double x_i = x[i], y_i = y[i], z_i = z[i], w_i = w[i];
            if (symmetric_) {
                for (int64_t j = i + 1; j < n_; ++j) row[j] += 2 * (x_i - x[j]) * (y_i - y[j]);
            } else {
                const auto xi = simd::broadcast(x_i), yi = simd::broadcast(y_i);
                const auto zi = simd::broadcast(z_i), wi = simd::broadcast(w_i);
                int64_t j = i + 1;
                for (; j + simd::lanes <= n_; j += simd::lanes) {
                    simd::store(row + j, simd::load(row + j) + (xi - simd::load(x + j)) * (yi - simd::load(y + j)) +
                                             (zi - simd::load(z + j)) * (wi - simd::load(w + j)));
                }
                for (; j < n_; ++j) row[j] += (x_i - x[j]) * (y_i - y[j]) + (z_i - z[j]) * (w_i - w[j]);
            }
            row[move.r] = move.delta_r[i];
            row[move.s] = move.delta_s[i];
        }
        row_bound_[i] = min_of(row + i + 1, n_ - i - 1);
    }

    void swap(int64_t r, int64_t s)
    {
        moves_.emplace_back();
        Move& move = moves_.back();
        move.r = r;
        move.s = s;
        move.x = difference(A_, r, s);
        move.z = difference(At_, r, s);
        move.b_out = difference(B_, perm_[s], perm_[r]);
        move.b_in = difference(Bt_, perm_[s], perm_[r]);
        std::swap(perm_[r], perm_[s]);
        move.y.resize(n_);
        move.w.resize(n_);
        for (int64_t k = 0; k < n_; ++k) {
            move.y[k] = -move.b_out[perm_[k]];
            move.w[k] = -move.b_in[perm_[k]];
            own_gradient_[k] -= move.x[k] * move.y[k] + move.z[k] * move.w[k];
        }
        own_gradient_[r] = gradient_at(r, perm_[r]);
        own_gradient_[s] = gradient_at(s, perm_[s]);
        move.delta_r = deltas_with(r);
        move.delta_s = deltas_with(s);

        lower_bounds(move);
        for (int64_t i : {r, s}) {
            const std::vector<double>& exact = i == r ? move.delta_r : move.delta_s;
            std::copy(exact.begin(), exact.end(), delta_.begin() + i * n_);
            row_bound_[i] = min_of(exact.data() + i + 1, n_ - i - 1);
            moves_seen_[i] = num_moves();
        }
    }

    std::vector<double> difference(const double* matrix, int64_t row, int64_t other) const
    {
        std::vector<double> result(n_);
        for (int64_t k = 0; k < n_; ++k) result[k] = matrix[row * n_ + k] - matrix[other * n_ + k];
        return result;
    }

    double gradient_at(int64_t i, int64_t v) const
    {
        double value = gradient_[i * n_ + v];
        for (const Move& move : moves_) value += move.z[i] * move.b_in[v] + move.x[i] * move.b_out[v];
        return value;
    }

    // delta(r, k) for all k, from row r and column perm[r] of the current gradient.
    std::vector<double> deltas_with(int64_t r) const
    {
        const int64_t u = perm_[r];
        std::vector<double> row(gradient_ + r * n_, gradient_ + (r + 1) * n_), result(n_);
        for (int64_t k = 0; k < n_; ++k) result[k] = gradient_[k * n_ + u];
        for (const Move& move : moves_) {
            const double x_r = move.x[r], z_r = move.z[r], in_u = move.b_in[u], out_u = move.b_out[u];
            const double *x = move.x.data(), *z = move.z.data(), *in = move.b_in.data(), *out = move.b_out.data();
            for (int64_t k = 0; k < n_; ++k) {
                row[k] += z_r * in[k] + x_r * out[k];
                result[k] += z[k] * in_u + x[k] * out_u;
            }
        }
        for (int64_t k = 0; k < n_; ++k) {
            result[k] += row[perm_[k]] - own_gradient_[r] - own_gradient_[k] + second_order(r, k);
        }
        return result;
    }

    // Lowers every row's bound by the most the move can have lowered one of its entries.
    void lower_bounds(const Move& move)
    {
        const auto range = [&](const std::vector<double>& values) {
            double low = std::numeric_limits<double>::infinity(), high = -low;
            for (int64_t k = 0; k < n_; ++k) {
                if (k == move.r || k == move.s) continue;
                low = std::min(low, values[k]);
                high = std::max(high, values[k]);
            }
            return std::pair{low, high};
        };
        const auto [x_low, x_high] = range(move.x);
        const auto [y_low, y_high] = range(move.y);
        const auto [z_low, z_high] = range(move.z);
        const auto [w_low, w_high] = range(move.w);
        for (int64_t i = 0; i < n_; ++i) {
            const double x = move.x[i], y = move.y[i], z = move.z[i], w = move.w[i];
            row_bound_[i] += std::min((x - x_low) * (y - y_high), (x - x_high) * (y - y_low)) +
                             std::min((z - z_low) * (w - w_high), (z - z_high) * (w - w_low));
            if (i < move.r) row_bound_[i] = std::min(row_bound_[i], move.delta_r[i]);
            if (i < move.s) row_bound_[i] = std::min(row_bound_[i], move.delta_s[i]);
        }
    }

    int64_t n_;
    const double *A_, *B_, *At_, *Bt_;
    bool symmetric_;
    const double* gradient_;  // at the permutation before the first move
    int64_t* perm_;
    std::vector<double> delta_;         // upper triangle used; rows may lag behind
    std::vector<double> own_gradient_;  // G[i][perm[i]], up to date
    std::vector<double> row_bound_;     // at most the smallest entry of each row
    std::vector<int64_t> moves_seen_;   // moves already applied to each row
    std::vector<Move> moves_;
};

// ---------------------------------------------------------------------------------------------
// Frank-Wolfe step of FAQ
// ---------------------------------------------------------------------------------------------

// One fused update of FAQ (Vogelstein et al. 2015). With R = P - Q, the objective along
// Q + alpha R is a quadratic whose coefficients follow from the gradients alone:
//
//     a = <R, G(P) - G(Q)> / 2,    b = <R, gradient at Q>,
//
// where G is the (linear) gradient map. P and the gradient are then moved to the new point.
// Returns alpha; writes ||P_old - P_new||_F to `step_norm`.
inline double faq_step(int64_t n, double* P, double* gradient, const double* gradient_at_q, const int64_t* cols,
                       bool maximize, double& step_norm)
{
    // <R, X> = <P, X> - sum_i X[i, cols[i]]
    double p_dot_gq = 0, p_dot_diff = 0, p_norm2 = 0;
    // Allow parallel accumulators only for the heuristic line search.
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
    for (int64_t i = 0; i < n * n; ++i) {
        p_dot_gq += P[i] * gradient_at_q[i];
        p_dot_diff += P[i] * (gradient[i] - gradient_at_q[i]);
        p_norm2 += P[i] * P[i];
    }
    double q_dot_gq = 0, q_dot_diff = 0, p_dot_q = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t k = i * n + cols[i];
        q_dot_gq += gradient_at_q[k];
        q_dot_diff += gradient[k] - gradient_at_q[k];
        p_dot_q += P[k];
    }
    const double b = p_dot_gq - q_dot_gq;
    const double a = 0.5 * (p_dot_diff - q_dot_diff);
    const double sign = maximize ? -1.0 : 1.0;

    double alpha;
    if (a * sign > 0 && 0 <= -b / (2 * a) && -b / (2 * a) <= 1) {
        alpha = -b / (2 * a);
    } else {
        alpha = (b + a) * sign < 0 ? 1.0 : 0.0;
    }

    // ||P - P_new|| = (1 - alpha) ||P - Q||
    const double r_norm2 = std::max(0.0, p_norm2 - 2 * p_dot_q + static_cast<double>(n));
    step_norm = (1 - alpha) * std::sqrt(r_norm2);

    if (alpha == 1) return alpha;
    const double beta = 1 - alpha;
    for (int64_t i = 0; i < n * n; ++i) {
        P[i] *= alpha;
        gradient[i] = alpha * gradient[i] + beta * gradient_at_q[i];
    }
    for (int64_t i = 0; i < n; ++i) P[i * n + cols[i]] += beta;
    return alpha;
}

}  // namespace assignite::qap
