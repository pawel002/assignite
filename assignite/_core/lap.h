// Linear sum assignment solver.
//
// The algorithm follows Jonker and Volgenant (1987): a cheap initialization assigns most rows,
// then each remaining row is assigned along a shortest augmenting path (Dijkstra on reduced
// costs). Compared with the textbook version:
//
//  - Rectangular problems (rows < columns) are supported. Column reduction is only valid for
//    square matrices, so it is skipped otherwise; augmenting row reduction only ever lowers the
//    price of a column it assigns, which keeps the prices of unassigned columns at zero as the
//    rectangular optimality conditions require.
//  - Augmenting row reduction gets a work budget. On smooth costs it can otherwise keep lowering
//    prices by tiny amounts for a very long time.
//  - The shortest path search is branch-free and vectorized: every step relaxes all columns at
//    once. Visited columns drop out by giving them a price of -inf, which makes their reduced cost
//    +inf. Predecessors are not stored; they are recovered for the few columns on the final path.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "simd.h"

namespace assignite {

enum class LapStatus { ok, infeasible, invalid };

// Solves a row-major problem with num_rows <= num_cols, assigning every row.
//
// Rows are `row_stride` apart. The stride must be a multiple of simd::lanes, and the padding
// entries between num_cols and row_stride must be +inf.
template <typename Cost>
class LapSolver {
public:
    LapSolver(const Cost* cost, int64_t num_rows, int64_t num_cols, int64_t row_stride)
        : cost_(cost),
          num_rows_(num_rows),
          num_cols_(num_cols),
          row_stride_(row_stride),
          column_price_(row_stride, 0),
          row_of_column_(num_cols, -1),
          column_of_row_(num_rows, -1)
    {
    }

    // Starts from these column prices instead of column reduction (square problems only).
    // Prices from a similar, previously solved problem make the solve much cheaper.
    void start_from_prices(const Cost* prices) { initial_prices_ = prices; }

    // Returns false if no assignment with finite cost exists.
    bool solve(int64_t assigned, const int64_t* columns)
    {
        std::vector<int64_t> free_rows;
        free_rows.reserve(num_rows_);
        if (initial_prices_ && num_rows_ == num_cols_) {
            std::copy(initial_prices_, initial_prices_ + num_cols_, column_price_.begin());
            for (int64_t row = 0; row < num_rows_; ++row) free_rows.push_back(row);
        } else if (num_rows_ == num_cols_) {
            if (!reduce_columns(free_rows)) return false;
        } else {
            // Distinct row minima are optimal at zero prices. They can still be displaced.
            for (int64_t row = 0; row < assigned; ++row) assign(row, columns[row]);
            for (int64_t row = assigned; row < num_rows_; ++row) free_rows.push_back(row);
        }

        if (!reduce_twice(free_rows)) return false;
        if (num_rows_ == num_cols_ && !refine_prices(free_rows)) return false;
        if (free_rows.empty()) return true;

        // Only unmatched rows need shortest paths. Most wide problems finish above.
        distance_.resize(row_stride_);
        free_penalty_.assign(row_stride_, infinity);
        free_columns_.reserve(num_cols_ - num_rows_ + free_rows.size());
        for (int64_t col = 0; col < num_cols_; ++col) {
            if (row_of_column_[col] < 0) {
                free_penalty_[col] = 0;
                free_columns_.push_back(col);
            }
        }
        for (int64_t row : free_rows) {
            if (!augment_along_shortest_path(row)) return false;
        }
        return true;
    }

    const std::vector<int64_t>& column_of_row() const { return column_of_row_; }

    // Optimal column prices (dual variables) after solve().
    const Cost* prices() const { return column_price_.data(); }

private:
    using Pack = simd::Pack<Cost>;

    static constexpr Cost infinity = std::numeric_limits<Cost>::infinity();

    // Minima are tracked per block of columns, so the hot loops only keep running minima and
    // the winning column is looked up afterwards inside one block.
    static constexpr int64_t block_size = 8 * simd::lanes;

    // Augmenting row reduction may spend this many row scans per free row and pass.
    static constexpr int64_t row_reduction_budget = 2;

    // Below one free column in this many, free columns are checked from a list rather than
    // tracked in the vectorized pass.
    static constexpr int64_t free_column_scan_ratio = 8;

    const Cost* row_costs(int64_t row) const { return cost_ + row * row_stride_; }

    // Column reduction and reduction transfer; square problems only.
    bool reduce_columns(std::vector<int64_t>& free_rows)
    {
        std::vector<int64_t> cheapest_row(row_stride_, 0);
        std::fill(column_price_.begin(), column_price_.begin() + num_cols_, infinity);
        for (int64_t row = 0; row < num_rows_; ++row) {
            const Cost* costs = row_costs(row);
            for (int64_t col = 0; col < row_stride_; col += simd::lanes) {
                simd::update_min(costs + col, row, &column_price_[col], &cheapest_row[col]);
            }
            // Prefer a diagonal entry on ties, so a constant matrix yields the identity.
            if (costs[row] == column_price_[row]) cheapest_row[row] = row;
        }

        std::vector<bool> owns_one_column(num_rows_, true);
        for (int64_t col = num_cols_ - 1; col >= 0; --col) {
            if (column_price_[col] == infinity) return false;
            const int64_t row = cheapest_row[col];
            if (column_of_row_[row] < 0) {
                assign(row, col);
            } else {
                owns_one_column[row] = false;
            }
        }

        for (int64_t row = 0; row < num_rows_; ++row) {
            const int64_t own_col = column_of_row_[row];
            if (own_col < 0) {
                free_rows.push_back(row);
                continue;
            }
            if (!owns_one_column[row]) continue;
            const Cost runner_up = best_alternative(row_costs(row), column_price_, own_col);
            if (runner_up != infinity) column_price_[own_col] -= runner_up;
        }
        return true;
    }

    Cost best_alternative(const Cost* costs, std::vector<Cost>& prices, int64_t exclude) const
    {
        const Cost saved = prices[exclude];
        prices[exclude] = -infinity;
        Pack smallest = simd::broadcast(infinity);
        for (int64_t col = 0; col < row_stride_; col += simd::lanes) {
            const Pack reduced = simd::load(costs + col) - simd::load(&prices[col]);
            smallest = simd::min(smallest, reduced);
        }
        prices[exclude] = saved;
        return simd::reduce_min(smallest);
    }

    bool reduce_twice(std::vector<int64_t>& free_rows)
    {
        for (int pass = 0; pass < 2 && !free_rows.empty(); ++pass) {
            if (!reduce_rows(free_rows)) return false;
        }
        return true;
    }

    // Square problems can restart from arbitrary column prices. On large
    // problems the extra bidding passes pay off even with fewer unmatched rows.
    bool refine_prices(std::vector<int64_t>& free_rows)
    {
        const int64_t unmatched = static_cast<int64_t>(free_rows.size());
        const bool crowded = unmatched > num_rows_ / 2;
        if (num_rows_ < 128 || (!crowded && (num_rows_ < 512 || unmatched <= num_rows_ / 5))) return true;
        if (unmatched * 5 > num_rows_ * 4 && try_sorted_assignment()) {
            free_rows.clear();
            return true;
        }

        Cost epsilon = price_step(free_rows) * (crowded ? num_cols_ / 2 : 32);
        if (!(epsilon > 0 && epsilon < infinity)) return true;
        const int passes = crowded ? 4 : 2;
        for (int pass = 0; pass < passes; ++pass) {
            if (!reduce_rows(free_rows, epsilon)) return false;
            epsilon /= 8;
            // Auction bids are approximate. Keep only the prices.
            std::fill(row_of_column_.begin(), row_of_column_.end(), -1);
            std::fill(column_of_row_.begin(), column_of_row_.end(), -1);
            free_rows.resize(num_rows_);
            for (int64_t row = 0; row < num_rows_; ++row) free_rows[row] = row;
        }
        return reduce_twice(free_rows);
    }

    // A rank-one matrix (even with row and column offsets) becomes Monge
    // after sorting its two factors. Differences cancel the offsets. Try
    // that order, then certify it against every edge of the original LAP.
    bool try_sorted_assignment()
    {
        const auto* a = row_costs(0);
        const auto* b = row_costs(1);
        std::vector<int64_t> rows(num_rows_), cols(num_cols_);
        std::vector<Cost> x(num_rows_), y(num_cols_), prices(row_stride_, 0);
        for (int64_t i = 0; i < num_rows_; ++i) {
            rows[i] = cols[i] = i;
            x[i] = row_costs(i)[0] - row_costs(i)[1];
            y[i] = a[i] - b[i];
            if (!std::isfinite(x[i]) || !std::isfinite(y[i])) return false;
        }
        if (x[0] == x[1]) return false;
        const bool descending = x[0] > x[1];
        std::sort(rows.begin(), rows.end(), [&](auto i, auto j) { return x[i] < x[j]; });
        std::sort(cols.begin(), cols.end(), [&](auto i, auto j) { return descending ? y[i] > y[j] : y[i] < y[j]; });

        // Pick a price difference that both neighboring rows accept.
        for (int64_t k = 1; k < num_rows_; ++k) {
            const auto* prev = row_costs(rows[k - 1]);
            const auto* curr = row_costs(rows[k]);
            const int64_t c = cols[k - 1], d = cols[k];
            const Cost hi = prev[d] - prev[c], lo = curr[d] - curr[c];
            if (!(lo < hi)) return false;
            prices[d] = prices[c] + (hi + lo) / 2;
            if (!std::isfinite(prices[d])) return false;
        }

        // Strict row minima under common prices prove optimality. A tie
        // or a failed inequality falls back to the general solver.
        for (int64_t i = 0; i < num_rows_; ++i) {
            const auto* costs = row_costs(rows[i]);
            const int64_t col = cols[i];
            const Cost alternative = best_alternative(costs, prices, col);
            if (!(costs[col] - prices[col] < alternative)) return false;
        }
        column_price_.swap(prices);
        for (int64_t i = 0; i < num_rows_; ++i) assign(rows[i], cols[i]);
        return true;
    }

    // Scale bids by a typical gap between the two cheapest columns, not
    // the row range: an expensive outlier can swamp meaningful differences.
    Cost price_step(const std::vector<int64_t>& free_rows) const
    {
        Cost gaps[8];
        for (int i = 0; i < 8; ++i) {
            Cost best, second;
            int64_t first_col, second_col;
            find_two_cheapest(free_rows[i * free_rows.size() / 8], best, first_col, second, second_col);
            gaps[i] = second == infinity ? 0 : second - best;
        }
        std::sort(gaps, gaps + 8);
        return gaps[3];
    }

    // Augmenting row reduction: a free row takes its cheapest column and lowers that column's
    // price as far as its second choice allows, evicting the previous owner.
    bool reduce_rows(std::vector<int64_t>& free_rows, Cost epsilon = 0)
    {
        const int64_t num_free = static_cast<int64_t>(free_rows.size());
        const int64_t budget = epsilon > 0 ? num_rows_ * 4 : row_reduction_budget * num_free;
        int64_t next = 0, num_still_free = 0, scans = 0;

        while (next < num_free) {
            if (scans == budget) {
                while (next < num_free) free_rows[num_still_free++] = free_rows[next++];
                break;
            }
            ++scans;
            const int64_t row = free_rows[next++];
            Cost best, second;
            int64_t best_col, second_col;
            find_two_cheapest(row, best, best_col, second, second_col);
            if (best_col < 0) return false;

            int64_t evicted = row_of_column_[best_col];
            const bool can_lower_price = second != infinity && (epsilon > 0 || second > best);
            if (epsilon > 0 || scans < next * num_cols_) {
                if (can_lower_price) {
                    column_price_[best_col] -= second - best + epsilon;
                } else if (evicted >= 0 && second_col >= 0) {
                    best_col = second_col;
                    evicted = row_of_column_[second_col];
                }
                if (evicted >= 0) {
                    if (can_lower_price)
                        free_rows[--next] = evicted;
                    else
                        free_rows[num_still_free++] = evicted;
                }
            } else if (evicted >= 0) {
                free_rows[num_still_free++] = evicted;
            }
            assign(row, best_col);
        }
        free_rows.resize(num_still_free);
        return true;
    }

    // Cheapest and second cheapest reduced cost in a row; ties are allowed.
    void find_two_cheapest(int64_t row, Cost& best, int64_t& best_col, Cost& second, int64_t& second_col) const
    {
        const Cost* costs = row_costs(row);
        Pack low = simd::broadcast(infinity), next = low;
        for (int64_t c = 0; c < row_stride_; c += simd::lanes) {
            const Pack val = simd::load(costs + c) - simd::load(&column_price_[c]);
            next = simd::min(next, simd::max(low, val));
            low = simd::min(low, val);
        }

        best = simd::reduce_min(low);
        best_col = best == infinity ? -1 : find_reduced_cost(costs, best, 0);
        second_col = -1;
        second = infinity;
        if (best_col < 0) return;

        // Remove one occurrence of the minimum. Its lane's runner-up is still eligible.
        Cost minima[simd::lanes];
        simd::store(minima, low);
        minima[best_col % simd::lanes] = infinity;
        second = simd::reduce_min(simd::min(simd::load(minima), next));
        if (second == best) second_col = find_reduced_cost(costs, best, best_col + 1);
    }

    int64_t find_reduced_cost(const Cost* costs, Cost value, int64_t start) const
    {
        int64_t col = start;
        for (; col + simd::lanes <= row_stride_; col += simd::lanes) {
            const Pack reduced = simd::load(costs + col) - simd::load(&column_price_[col]);
            if (simd::reduce_min(reduced) == value) break;
        }
        for (; col < num_cols_; ++col) {
            if (costs[col] - column_price_[col] == value) return col;
        }
        return -1;
    }

    // A column reached by the shortest path search.
    struct Visit {
        int64_t col;
        int64_t row;  // the row assigned to `col`, relaxed next
        Cost price;   // price of `col` before the search
        Cost distance;
        Cost offset;  // subtracted from the reduced costs of `row` when relaxing it
    };

    struct ClosestColumns {
        Cost distance = infinity;
        int64_t col = -1;
        Cost free_distance = infinity;
        int64_t free_col = -1;
    };

    // Lowers the distance of every column through one row and finds the closest columns.
    // When free columns are common they are tracked in the same pass; otherwise they are
    // checked from the list afterwards.
    template <bool track_free_in_pass>
    ClosestColumns relax(const Cost* costs, Cost offset)
    {
        const Pack offset_pack = simd::broadcast(offset);
        ClosestColumns closest;
        int64_t closest_block = -1, closest_free_block = -1;

        for (int64_t block = 0; block < row_stride_; block += block_size) {
            const int64_t block_end = std::min(block + block_size, row_stride_);
            Pack block_min = simd::broadcast(infinity), block_free_min = block_min;
            for (int64_t col = block; col < block_end; col += simd::lanes) {
                const Pack reduced = simd::load(costs + col) - simd::load(&column_price_[col]) - offset_pack;
                const Pack distance = simd::min(simd::load(&distance_[col]), reduced);
                simd::store(&distance_[col], distance);
                block_min = simd::min(block_min, distance);
                if constexpr (track_free_in_pass) {
                    block_free_min = simd::min(block_free_min, distance + simd::load(&free_penalty_[col]));
                }
            }
            const Cost smallest = simd::reduce_min(block_min);
            if (smallest < closest.distance) {
                closest.distance = smallest;
                closest_block = block;
            }
            if constexpr (track_free_in_pass) {
                const Cost smallest_free = simd::reduce_min(block_free_min);
                if (smallest_free < closest.free_distance) {
                    closest.free_distance = smallest_free;
                    closest_free_block = block;
                }
            }
        }

        closest.col = find_distance(closest_block, closest.distance, false);
        if constexpr (track_free_in_pass) {
            if (closest.free_distance == closest.distance) {
                closest.free_col = find_distance(closest_free_block, closest.free_distance, true);
            }
        } else {
            for (int64_t col : free_columns_) {
                if (distance_[col] < closest.free_distance) {
                    closest.free_distance = distance_[col];
                    closest.free_col = col;
                }
            }
        }
        return closest;
    }

    int64_t find_distance(int64_t block, Cost value, bool free_only) const
    {
        if (block < 0) return -1;
        const int64_t block_end = std::min(block + block_size, row_stride_);
        for (int64_t col = block; col < block_end; ++col) {
            const Cost distance = free_only ? distance_[col] + free_penalty_[col] : distance_[col];
            if (distance == value) return col;
        }
        return -1;
    }

    bool augment_along_shortest_path(int64_t start_row)
    {
        const bool many_free_columns = static_cast<int64_t>(free_columns_.size()) * free_column_scan_ratio > num_cols_;
        const int64_t sink = many_free_columns ? shortest_path<true>(start_row) : shortest_path<false>(start_row);
        if (sink < 0) return false;

        free_penalty_[sink] = infinity;
        free_columns_.erase(std::find(free_columns_.begin(), free_columns_.end(), sink));
        return true;
    }

    // Dijkstra from `start_row` to the nearest free column; returns it, or -1 if none is reachable.
    // Augments the matching and updates the column prices.
    template <bool track_free_in_pass>
    int64_t shortest_path(int64_t start_row)
    {
        std::fill(distance_.begin(), distance_.end(), infinity);
        visits_.clear();

        ClosestColumns closest = relax<track_free_in_pass>(row_costs(start_row), 0);
        int64_t sink = -1;
        while (closest.distance != infinity) {
            if (closest.free_distance == closest.distance) {
                sink = closest.free_col;
                break;
            }
            const int64_t col = closest.col;
            const int64_t row = row_of_column_[col];
            const Cost* costs = row_costs(row);
            const Cost offset = costs[col] - column_price_[col] - closest.distance;
            visits_.push_back({col, row, column_price_[col], closest.distance, offset});
            column_price_[col] = -infinity;
            distance_[col] = infinity;
            closest = relax<track_free_in_pass>(costs, offset);
        }

        if (sink < 0) return -1;
        augment(start_row, sink, closest.distance);
        return sink;
    }

    // A predecessor must have been visited earlier. Trace long paths backwards
    // in one pass, then prefer the first predecessor on ties in a short prefix.
    void augment(int64_t start_row, int64_t sink, Cost length)
    {
        for (const Visit& v : visits_) column_price_[v.col] = v.price + (v.distance - length);
        int64_t col = sink;
        Cost price = column_price_[sink];
        Cost distance = length;
        auto end = visits_.end();
        while (end != visits_.begin() && row_costs(start_row)[col] - price != distance) {
            // Reproduce relax's arithmetic using the prices before this search.
            auto reaches = [&](const Visit& v) { return row_costs(v.row)[col] - price - v.offset == distance; };
            if (end - visits_.begin() <= 32) {
                const auto pred = std::find_if(visits_.begin(), end, reaches);
                if (pred == end) break;
                end = pred;
            } else {
                --end;
                if (!reaches(*end)) continue;
            }
            assign(end->row, col);
            col = end->col;
            price = end->price;
            distance = end->distance;
        }
        assign(start_row, col);
    }

    void assign(int64_t row, int64_t col)
    {
        column_of_row_[row] = col;
        row_of_column_[col] = row;
    }

    const Cost* cost_;
    const Cost* initial_prices_ = nullptr;
    int64_t num_rows_, num_cols_, row_stride_;

    // Padded to row_stride_ so the vectorized loops need no tail handling.
    std::vector<Cost> column_price_;
    std::vector<Cost> distance_;
    std::vector<Cost> free_penalty_;  // 0 for free columns, +inf otherwise

    std::vector<int64_t> row_of_column_;
    std::vector<int64_t> column_of_row_;
    std::vector<int64_t> free_columns_;
    std::vector<Visit> visits_;
};

// True if any value is NaN, or -inf after the negation applied for maximization.
template <typename Cost>
bool contains_invalid(const Cost* values, int64_t count, bool maximize)
{
    const Cost unbounded = maximize ? std::numeric_limits<Cost>::infinity() : -std::numeric_limits<Cost>::infinity();
    bool invalid = false;
    for (int64_t i = 0; i < count; ++i) invalid |= (values[i] != values[i]) | (values[i] == unbounded);
    return invalid;
}

// If every row has a different cheapest column, those choices attain the
// sum of the row lower bounds. This is common when rows^2 <= columns.
template <typename Cost>
int64_t assign_independent_prefix(const Cost* cost, int64_t rows, int64_t cols, bool maximize, int64_t* row_ind,
                                  int64_t* col_ind)
{
    constexpr int64_t block_size = 8 * simd::lanes;
    const Cost infinity = std::numeric_limits<Cost>::infinity();
    const auto zero = simd::broadcast(Cost(0));
    for (int64_t row = 0; row < rows; ++row) {
        const Cost* values = cost + row * cols;
        Cost best = infinity;
        int64_t winner = -1;
        int64_t col = 0;
        for (; col + block_size <= cols; col += block_size) {
            auto smallest = simd::broadcast(infinity);
            for (int64_t i = 0; i < block_size; i += simd::lanes) {
                auto v = simd::load(values + col + i);
                smallest = simd::min(smallest, maximize ? zero - v : v);
            }
            const Cost value = simd::reduce_min(smallest);
            if (value < best) {
                best = value;
                winner = col;
            }
        }
        for (; col < cols; ++col) {
            const Cost value = maximize ? -values[col] : values[col];
            if (value < best) {
                best = value;
                winner = col;
            }
        }
        if (winner < 0) return row;
        winner = std::find(values + winner, values + cols, maximize ? -best : best) - values;
        if (winner == cols) return row;
        if (std::find(col_ind, col_ind + row, winner) != col_ind + row) return row;
        row_ind[row] = row;
        col_ind[row] = winner;
    }
    return rows;
}

// Copies the costs into rows of `stride` entries, optionally transposed and negated, and fills
// the padding at the end of each row with +inf.
template <typename Cost>
void copy_costs(const Cost* cost, int64_t num_rows, int64_t num_cols, bool transpose, bool negate, int64_t stride,
                Cost* working)
{
    const int64_t working_rows = transpose ? num_cols : num_rows;
    const int64_t working_cols = transpose ? num_rows : num_cols;
    for (int64_t r = 0; r < working_rows; ++r) {
        std::fill(working + r * stride + working_cols, working + (r + 1) * stride,
                  std::numeric_limits<Cost>::infinity());
    }

    const Cost sign = negate ? Cost(-1) : Cost(1);
    if (!transpose) {
        for (int64_t r = 0; r < num_rows; ++r) {
            for (int64_t c = 0; c < num_cols; ++c) working[r * stride + c] = sign * cost[r * num_cols + c];
        }
        return;
    }
    // Tiles keep both the reads and the strided writes within a few cache lines.
    constexpr int64_t tile = 32;
    for (int64_t row_start = 0; row_start < num_rows; row_start += tile) {
        const int64_t row_end = std::min(row_start + tile, num_rows);
        for (int64_t col_start = 0; col_start < num_cols; col_start += tile) {
            const int64_t col_end = std::min(col_start + tile, num_cols);
            for (int64_t r = row_start; r < row_end; ++r) {
                for (int64_t c = col_start; c < col_end; ++c) working[c * stride + r] = sign * cost[r * num_cols + c];
            }
        }
    }
}

// Solves min (or max) sum of cost[row, col] over a matching that covers the smaller dimension.
// Writes min(num_rows, num_cols) (row, column) pairs to row_ind/col_ind, sorted by row.
//
// `prices` (square problems only, may be null) warm-starts the solver: it is read as the
// starting column prices and overwritten with the optimal ones. When solving a sequence of
// similar problems with the same `maximize`, passing the same buffer each time saves work.
template <typename Cost>
LapStatus solve_linear_sum_assignment(const Cost* cost, int64_t num_rows, int64_t num_cols, bool maximize,
                                      int64_t* row_ind, int64_t* col_ind, Cost* prices = nullptr)
{
    if (num_rows == 0 || num_cols == 0) return LapStatus::ok;
    if (contains_invalid(cost, num_rows * num_cols, maximize)) return LapStatus::invalid;

    // The solver minimizes, needs rows <= columns and a row stride padded to whole packs.
    const bool transpose = num_rows > num_cols;
    const int64_t rows = transpose ? num_cols : num_rows;
    const int64_t cols = transpose ? num_rows : num_cols;
    int64_t assigned = 0;
    if (cols >= 64 && rows <= cols / rows && (!transpose || rows == 1)) {
        assigned = assign_independent_prefix(cost, rows, cols, maximize, transpose ? col_ind : row_ind,
                                             transpose ? row_ind : col_ind);
        if (assigned == rows) return LapStatus::ok;
    }
    int64_t stride = (cols + simd::lanes - 1) / simd::lanes * simd::lanes;
    // At large power-of-two strides the transposed writes compete for
    // the same cache sets. Shift successive rows by one tile.
    if (transpose && stride % 512 == 0) stride += 32;

    std::unique_ptr<Cost[]> working;  // left uninitialized: copy_costs writes every entry
    const Cost* matrix = cost;
    if (transpose || maximize || stride != cols) {
        working.reset(new Cost[rows * stride]);
        copy_costs(cost, num_rows, num_cols, transpose, maximize, stride, working.get());
        matrix = working.get();
    }

    LapSolver<Cost> solver(matrix, rows, cols, stride);
    const bool warm_start = prices && num_rows == num_cols;
    if (warm_start) solver.start_from_prices(prices);
    if (!solver.solve(assigned, col_ind)) return LapStatus::infeasible;
    if (warm_start) std::copy(solver.prices(), solver.prices() + cols, prices);
    const std::vector<int64_t>& column_of_row = solver.column_of_row();

    if (!transpose) {
        for (int64_t r = 0; r < rows; ++r) {
            row_ind[r] = r;
            col_ind[r] = column_of_row[r];
        }
    } else {
        // Solver rows are original columns; list the pairs by original row.
        std::vector<int64_t> column_of_original_row(num_rows, -1);
        for (int64_t c = 0; c < rows; ++c) column_of_original_row[column_of_row[c]] = c;
        int64_t k = 0;
        for (int64_t r = 0; r < num_rows; ++r) {
            if (column_of_original_row[r] < 0) continue;
            row_ind[k] = r;
            col_ind[k] = column_of_original_row[r];
            ++k;
        }
    }
    return LapStatus::ok;
}

}  // namespace assignite
