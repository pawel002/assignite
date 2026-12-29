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
//  - The shortest path search rarely looks at whole rows. Every row keeps a shortlist of the
//    columns with its smallest reduced costs, and a lower bound for all the others. Prices only
//    fall, so the bound stays valid, and the rest of a row is relaxed only if the search gets as
//    far as that bound. The result is exact, whatever the shortlists contain.
//  - Columns are handled in packs of simd::lanes. Visited columns drop out by giving them a price
//    of -inf, which makes their reduced cost +inf. Predecessors are not stored; they are recovered
//    for the few columns on the final path.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "simd.h"
#include "small_lap.h"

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
          column_of_row_(num_rows, -1),
          num_packs_(row_stride / simd::lanes),
          shortlist_size_(num_packs_ <= 3 * max_shortlist ? num_packs_ : max_shortlist),
          shortlists_(num_rows * shortlist_size_),
          outside_(num_rows, -infinity),
          built_at_(num_rows, -1),
          all_packs_(num_packs_)
    {
        std::iota(all_packs_.begin(), all_packs_.end(), 0);
    }

    // Bases the column reduction on the solution of a similar problem (square problems only),
    // which makes the solve much cheaper: its column prices, and the partner of every row.
    void start_from(const Cost* prices, const int64_t* partners)
    {
        initial_prices_ = prices;
        initial_partners_ = partners;
    }

    // Returns false if no assignment with finite cost exists.
    bool solve(int64_t assigned, const int64_t* columns)
    {
        std::vector<int64_t> free_rows;
        free_rows.reserve(num_rows_);
        if (num_rows_ == num_cols_) {
            if (!reduce_columns(free_rows)) return false;
        } else {
            // Distinct row minima are optimal at zero prices. They can still be displaced.
            for (int64_t row = 0; row < assigned; ++row) assign(row, columns[row]);
            for (int64_t row = assigned; row < num_rows_; ++row) free_rows.push_back(row);
        }

        if (!reduce_twice(free_rows)) return false;
        if (num_rows_ == num_cols_ && !refine_prices(free_rows)) return false;
        if (free_rows.empty()) return true;

        prepare_search();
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

    // Packs on a row's shortlist.
    static constexpr int64_t max_shortlist = 6;

    // Augmenting row reduction may spend this many row scans per free row and pass.
    static constexpr int64_t row_reduction_budget = 2;

    const Cost* row_costs(int64_t row) const { return cost_ + row * row_stride_; }

    void prepare_search()
    {
        search_price_ = column_price_;
        distance_.resize(row_stride_);
        pack_distance_.resize((num_packs_ + simd::lanes - 1) / simd::lanes * simd::lanes);
        free_penalty_.assign(row_stride_, infinity);
        for (int64_t col = 0; col < num_cols_; ++col) {
            if (row_of_column_[col] < 0) free_penalty_[col] = 0;
        }
    }

    // Column reduction and reduction transfer; square problems only.
    bool reduce_columns(std::vector<int64_t>& free_rows)
    {
        std::vector<simd::Index<Cost>> cheapest_row(row_stride_, 0);
        std::fill(column_price_.begin(), column_price_.begin() + num_cols_, infinity);
        for (int64_t row = 0; row < num_rows_; ++row) {
            const Cost* costs = row_costs(row);
            // With starting prices, compare the rows by how much each column exceeds the row's
            // cheapest one. This carries the prices over to costs that have changed since.
            Cost offset = 0;
            if (initial_prices_) {
                Pack smallest = simd::broadcast(infinity);
                for (int64_t col = 0; col < row_stride_; col += simd::lanes) {
                    smallest = simd::min(simd::load(costs + col) - simd::load(&initial_prices_[col]), smallest);
                }
                offset = simd::reduce_min(smallest);
                if (offset == infinity) return false;
            }
            const Pack offset_pack = simd::broadcast(offset);
            for (int64_t col = 0; col < row_stride_; col += simd::lanes) {
                simd::update_min(simd::load(costs + col) - offset_pack, static_cast<simd::Index<Cost>>(row),
                                 &column_price_[col], &cheapest_row[col]);
            }
            // Break ties in favor of the previous assignment, or of the diagonal, so that a constant
            // matrix yields the identity.
            const int64_t partner = initial_partners_ ? initial_partners_[row] : row;
            if (costs[partner] - offset == column_price_[partner])
                cheapest_row[partner] = static_cast<simd::Index<Cost>>(row);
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
            // No column has a smaller reduced cost than the row's own one.
            Cost best, runner_up;
            int64_t best_col, second_col;
            find_two_cheapest(row, !initial_prices_, best, best_col, runner_up, second_col);
            if (runner_up != infinity) column_price_[own_col] -= runner_up - best;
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
            smallest = simd::min(reduced, smallest);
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
        std::fill(outside_.begin(), outside_.end(), -infinity);  // The bids outdate every shortlist.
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
    Cost price_step(const std::vector<int64_t>& free_rows)
    {
        Cost gaps[8];
        for (int i = 0; i < 8; ++i) {
            Cost best, second;
            int64_t first_col, second_col;
            find_two_cheapest(free_rows[i * free_rows.size() / 8], false, best, first_col, second, second_col);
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
        const int64_t budget = epsilon > 0 ? num_rows_ * 6 : row_reduction_budget * num_free;
        int64_t next = 0, num_still_free = 0, scans = 0;
        // Starting prices leave too few scans per row for shortlists to pay off, too.
        const bool use_shortlist = epsilon == 0 && num_rows_ == num_cols_ && !initial_prices_;

        while (next < num_free) {
            if (scans == budget) {
                while (next < num_free) free_rows[num_still_free++] = free_rows[next++];
                break;
            }
            ++scans;
            const int64_t row = free_rows[next++];
            Cost best, second;
            int64_t best_col, second_col;
            find_two_cheapest(row, use_shortlist, best, best_col, second, second_col);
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

    // Cheapest and second cheapest reduced cost in a row; ties are allowed. `second_col` is only
    // looked up for ties. Bids change the prices too quickly for shortlists to pay off.
    void find_two_cheapest(int64_t row, bool use_shortlist, Cost& best, int64_t& best_col, Cost& second,
                           int64_t& second_col)
    {
        if (!use_shortlist) return scan_packs(row, all_packs_.data(), num_packs_, best, best_col, second, second_col);
        if (outside_[row] == -infinity) build_shortlist(row);
        scan_packs(row, shortlist(row), shortlist_size_, best, best_col, second, second_col);
        if (second <= outside_[row]) return;
        build_shortlist(row);
        scan_packs(row, shortlist(row), shortlist_size_, best, best_col, second, second_col);
    }

    void scan_packs(int64_t row, const int32_t* packs, int64_t count, Cost& best, int64_t& best_col, Cost& second,
                    int64_t& second_col) const
    {
        const Cost* costs = row_costs(row);
        const auto reduced = [&](int64_t k) {
            const int64_t col = packs[k] * simd::lanes;
            return simd::load(costs + col) - simd::load(&column_price_[col]);
        };
        Pack low = simd::broadcast(infinity), next = low;
        for (int64_t k = 0; k < count; ++k) {
            const Pack value = reduced(k);
            next = simd::min(simd::max(low, value), next);
            low = simd::min(value, low);
        }
        best = simd::reduce_min(low);
        second = infinity;
        best_col = second_col = -1;
        if (best == infinity) return;

        for (int64_t k = 0; k < count && second_col < 0; ++k) {
            const Pack value = reduced(k);
            if (simd::reduce_min(value) != best) continue;
            for (int64_t lane = 0; lane < simd::lanes; ++lane) {
                if (simd::lane(value, lane) != best) continue;
                const int64_t col = packs[k] * simd::lanes + lane;
                if (best_col >= 0) {
                    second_col = col;
                    break;
                }
                best_col = col;
            }
            if (second_col < 0 && second == infinity) {
                // Remove the winner. Its lane's runner-up is still eligible.
                Cost minima[simd::lanes];
                simd::store(minima, low);
                minima[best_col % simd::lanes] = infinity;
                second = simd::reduce_min(simd::min(simd::load(minima), next));
                if (second != best) return;
            }
        }
        second = best;
    }

    // A column reached by the shortest path search.
    struct Visit {
        int64_t col;
        int64_t row;  // the row assigned to `col`, relaxed next
        Cost distance;
        Cost offset;  // subtracted from the reduced costs of `row` when relaxing it
    };

    // A relaxed row whose packs outside the shortlist were skipped. They all lie at `distance`
    // or further, so they only matter once the search gets that far.
    struct Skipped {
        Cost distance;
        int64_t row;
        Cost offset;
        bool operator<(const Skipped& other) const { return distance > other.distance; }  // min-heap
    };

    // Dijkstra from `start_row` to the nearest free column, then augments the matching along the
    // path and updates the prices. Returns false if no free column can be reached.
    bool augment_along_shortest_path(int64_t start_row)
    {
        std::fill(distance_.begin(), distance_.end(), infinity);
        std::fill(pack_distance_.begin(), pack_distance_.end(), infinity);
        visits_.clear();
        skipped_.clear();
        free_distance_ = infinity;

        relax(start_row, 0);
        while (true) {
            Cost closest = closest_distance();
            while (!skipped_.empty() && skipped_.front().distance <= closest &&
                   skipped_.front().distance < free_distance_) {
                relax_skipped();
                closest = closest_distance();
            }
            if (free_distance_ <= closest) break;

            const int64_t col = find_closest(closest);
            const int64_t row = row_of_column_[col];
            const Cost offset = row_costs(row)[col] - column_price_[col] - closest;
            visits_.push_back({col, row, closest, offset});
            // Visited columns drop out: a price of -inf makes their reduced cost +inf.
            search_price_[col] = -infinity;
            distance_[col] = infinity;
            const int64_t pack = col / simd::lanes;
            pack_distance_[pack] = simd::reduce_min(simd::load(&distance_[pack * simd::lanes]));
            relax(row, offset);
        }
        if (free_distance_ == infinity) return false;

        int64_t sink = 0;
        while (distance_[sink] + free_penalty_[sink] != free_distance_) ++sink;
        augment(start_row, sink, free_distance_);
        free_penalty_[sink] = infinity;
        return true;
    }

    // Lowers the distances of the columns on the row's shortlist.
    void relax(int64_t row, Cost offset)
    {
        // On smooth costs too many columns are similarly close for shortlists to help.
        ++num_relaxed_;
        if (num_too_short_ > 16 + num_relaxed_ / 16) return relax_packs(row, offset, all_packs_.data(), num_packs_);

        if (outside_[row] == -infinity) build_shortlist(row);
        relax_packs(row, offset, shortlist(row), shortlist_size_);
        const Cost distance = outside_[row] - offset;
        if (distance < free_distance_) {
            skipped_.push_back({distance, row, offset});
            std::push_heap(skipped_.begin(), skipped_.end());
        }
    }

    // The nearest skipped columns may now be the closest ones. An outdated shortlist is renewed
    // first; if that does not push the skipped ones far enough away, the whole row is relaxed.
    void relax_skipped()
    {
        std::pop_heap(skipped_.begin(), skipped_.end());
        const auto [distance, row, offset] = skipped_.back();
        skipped_.pop_back();
        ++num_too_short_;
        if (built_at_[row] != num_price_changes_) {
            build_shortlist(row);
            relax(row, offset);
        } else {
            relax_packs(row, offset, all_packs_.data(), num_packs_);
        }
    }

    void relax_packs(int64_t row, Cost offset, const int32_t* packs, int64_t count)
    {
        const Cost* costs = row_costs(row);
        const Pack offset_pack = simd::broadcast(offset);
        Pack closest_free = simd::broadcast(infinity);
        for (int64_t k = 0; k < count; ++k) {
            const int64_t col = packs[k] * simd::lanes;
            const Pack reduced = simd::load(costs + col) - simd::load(&search_price_[col]) - offset_pack;
            const Pack distance = simd::min(reduced, simd::load(&distance_[col]));
            simd::store(&distance_[col], distance);
            pack_distance_[packs[k]] = simd::reduce_min(distance);
            closest_free = simd::min(distance + simd::load(&free_penalty_[col]), closest_free);
        }
        free_distance_ = std::min(free_distance_, simd::reduce_min(closest_free));
    }

    Cost closest_distance() const
    {
        Pack closest = simd::broadcast(infinity);
        for (size_t i = 0; i < pack_distance_.size(); i += simd::lanes) {
            closest = simd::min(simd::load(&pack_distance_[i]), closest);
        }
        return simd::reduce_min(closest);
    }

    int64_t find_closest(Cost distance) const
    {
        int64_t group = 0;
        while (simd::reduce_min(simd::load(&pack_distance_[group])) != distance) group += simd::lanes;
        const int64_t pack = group + simd::find_lane(&pack_distance_[group], distance);
        return pack * simd::lanes + simd::find_lane(&distance_[pack * simd::lanes], distance);
    }

    // Keeps the packs of columns with the smallest reduced costs. Prices only ever fall, which
    // raises reduced costs, so `outside_` stays a lower bound for all the other packs.
    void build_shortlist(int64_t row)
    {
        built_at_[row] = num_price_changes_;
        if (shortlist_size_ == num_packs_) {
            std::copy(all_packs_.begin(), all_packs_.end(), shortlist(row));
            outside_[row] = infinity;
            return;
        }
        const Cost* costs = row_costs(row);
        // The best packs in increasing order, and one more for the bound.
        Cost lowest[max_shortlist + 1];
        int32_t packs[max_shortlist + 1];
        std::fill_n(lowest, shortlist_size_ + 1, infinity);
        std::fill_n(packs, shortlist_size_ + 1, 0);
        for (int64_t pack = 0; pack < num_packs_; ++pack) {
            const int64_t col = pack * simd::lanes;
            const Cost cost = simd::reduce_min(simd::load(costs + col) - simd::load(&column_price_[col]));
            if (!(cost < lowest[shortlist_size_])) continue;
            int64_t k = shortlist_size_;
            for (; k > 0 && cost < lowest[k - 1]; --k) {
                lowest[k] = lowest[k - 1];
                packs[k] = packs[k - 1];
            }
            lowest[k] = cost;
            packs[k] = static_cast<int32_t>(pack);
        }
        std::copy_n(packs, shortlist_size_, shortlist(row));
        outside_[row] = lowest[shortlist_size_];
    }

    int32_t* shortlist(int64_t row) { return &shortlists_[row * shortlist_size_]; }

    // Predecessors are not stored: a row reached `col` if relaxing it reproduces the distance
    // exactly. A predecessor must have been visited earlier, so one backward pass suffices.
    void augment(int64_t start_row, int64_t sink, Cost length)
    {
        int64_t col = sink;
        Cost distance = length;
        for (auto visit = visits_.rbegin(); visit != visits_.rend(); ++visit) {
            if (row_costs(visit->row)[col] - column_price_[col] - visit->offset != distance) continue;
            assign(visit->row, col);
            col = visit->col;
            distance = visit->distance;
        }
        assert(row_costs(start_row)[col] - column_price_[col] == distance);
        assign(start_row, col);
        for (const Visit& visit : visits_) {
            column_price_[visit.col] += visit.distance - length;
            search_price_[visit.col] = column_price_[visit.col];
        }
        ++num_price_changes_;
    }

    void assign(int64_t row, int64_t col)
    {
        column_of_row_[row] = col;
        row_of_column_[col] = row;
    }

    const Cost* cost_;
    const Cost* initial_prices_ = nullptr;
    const int64_t* initial_partners_ = nullptr;
    int64_t num_rows_, num_cols_, row_stride_;

    // Padded to row_stride_ so the vectorized loops need no tail handling.
    std::vector<Cost> column_price_;
    std::vector<int64_t> row_of_column_;
    std::vector<int64_t> column_of_row_;

    // Shortest path search.
    std::vector<Cost> search_price_;  // column prices, -inf for visited columns
    std::vector<Cost> distance_;
    std::vector<Cost> pack_distance_;  // minimum of each pack of distance_
    std::vector<Cost> free_penalty_;   // 0 for free columns, +inf otherwise
    Cost free_distance_ = infinity;    // distance of the closest free column
    std::vector<Visit> visits_;
    std::vector<Skipped> skipped_;

    // Shortlists: for every row, the packs of columns with the smallest reduced costs.
    int64_t num_packs_, shortlist_size_;
    int64_t num_price_changes_ = 0;
    std::vector<int32_t> shortlists_;
    std::vector<Cost> outside_;      // lower bound on the reduced costs outside the shortlist
    std::vector<int64_t> built_at_;  // num_price_changes_ when the shortlist was built
    std::vector<int32_t> all_packs_;
    int64_t num_relaxed_ = 0, num_too_short_ = 0;
};

// True if any value is NaN, or -inf after the negation applied for maximization.
template <typename Cost>
bool contains_invalid(const Cost* values, int64_t count, bool maximize)
{
    constexpr Cost infinity = std::numeric_limits<Cost>::infinity();
    // As wide as Cost: GCC does not vectorize these loops with a bool. NaN fails every comparison.
    simd::Index<Cost> invalid = 0;
    if (maximize) {
        for (int64_t i = 0; i < count; ++i) invalid |= !(values[i] < infinity);
    } else {
        for (int64_t i = 0; i < count; ++i) invalid |= !(values[i] > -infinity);
    }
    return invalid != 0;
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
                smallest = simd::min(maximize ? zero - v : v, smallest);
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

// Up to this many columns, the compact solver is usually faster than the general one.
inline constexpr int64_t max_small_cols = 40;
static_assert(max_small_cols <= 504, "the compact solver does not support the extra padding of larger tall problems");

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
// `col_ind` must then hold the previous assignment (any permutation the first time).
template <typename Cost>
LapStatus solve_linear_sum_assignment(const Cost* cost, int64_t num_rows, int64_t num_cols, bool maximize,
                                      int64_t* row_ind, int64_t* col_ind, Cost* prices = nullptr)
{
    if (num_rows == 0 || num_cols == 0) return LapStatus::ok;
    // Repeated solves come from the QAP methods, which have validated their inputs.
    if (!prices && contains_invalid(cost, num_rows * num_cols, maximize)) return LapStatus::invalid;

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

    const bool copy = transpose || maximize || stride != cols;
    Buffer<Cost> working(copy ? rows * stride : 0);
    if (copy) copy_costs(cost, num_rows, num_cols, transpose, maximize, stride, &working[0]);
    const Cost* matrix = copy ? &working[0] : cost;

    const auto write_result = [&](const auto& column_of) {
        if (!transpose) {
            for (int64_t r = 0; r < rows; ++r) {
                row_ind[r] = r;
                col_ind[r] = column_of(r);
            }
            return;
        }
        // Solver rows are original columns; list the pairs by original row.
        std::vector<int64_t> column_of_original_row(num_rows, -1);
        for (int64_t c = 0; c < rows; ++c) column_of_original_row[column_of(c)] = c;
        int64_t k = 0;
        for (int64_t r = 0; r < num_rows; ++r) {
            if (column_of_original_row[r] < 0) continue;
            row_ind[k] = r;
            col_ind[k] = column_of_original_row[r];
            ++k;
        }
    };

    if (!prices && cols <= max_small_cols) {
        SmallAssignment<Cost> solver(cols);
        // The general solver sorts out whether an infinite total means infeasible or an overflow.
        if (std::isfinite(solver.solve(matrix, rows, cols))) {
            write_result([&](int64_t r) { return solver.column_of(r); });
            return LapStatus::ok;
        }
    }

    LapSolver<Cost> solver(matrix, rows, cols, stride);
    const bool warm_start = prices && num_rows == num_cols;
    if (warm_start) solver.start_from(prices, col_ind);
    if (!solver.solve(assigned, col_ind)) return LapStatus::infeasible;
    if (warm_start) std::copy(solver.prices(), solver.prices() + cols, prices);
    write_result([&](int64_t r) { return solver.column_of_row()[r]; });
    return LapStatus::ok;
}

}  // namespace assignite
