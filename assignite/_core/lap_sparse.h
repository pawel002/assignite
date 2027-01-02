// Linear assignment solver for sparse matrices.
//
// Works like the dense solver in lap.h, but on a matrix that only stores the allowed pairs: a cheap
// initialization assigns most rows, then each remaining row is assigned along a shortest augmenting
// path. The differences are:
//
//  - The search keeps the columns it has reached in a heap and never looks at the others, so its
//    cost depends on the part of the graph it explores and not on the number of columns.
//  - Only long rows get a shortlist. Short rows are read as they are.
//  - Square problems improve the prices in bidding rounds (Bertsekas' auction algorithm) before the
//    search. Without them, the search explores much of the graph again for every remaining row.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace assignite {

// Assigns every row of a matrix in CSR format with num_rows <= num_cols.
class LapSparseSolver {
public:
    LapSparseSolver(const int64_t* offsets, const int32_t* cols, const double* costs, int32_t num_rows,
                    int32_t num_cols)
        : offsets_(offsets),
          cols_(cols),
          costs_(costs),
          num_rows_(num_rows),
          num_cols_(num_cols),
          price_(num_cols, 0),
          row_of_column_(num_cols, -1),
          column_of_row_(num_rows, -1),
          cost_of_row_(num_rows),
          outside_(num_rows, infinity)
    {
        bool any_long = false;
        for (int32_t row = 0; row < num_rows; ++row) {
            if (!is_long(row)) continue;
            outside_[row] = -infinity;
            any_long = true;
        }
        if (any_long) {
            short_cols_.resize(num_rows * shortlist_size);
            short_costs_.resize(num_rows * shortlist_size);
        }
    }

    // Returns false if no assignment with finite cost exists.
    bool solve()
    {
        std::vector<int32_t> free_rows;
        const bool square = num_rows_ == num_cols_;
        if (square) {
            if (!reduce_columns(free_rows)) return false;
        } else {
            unassign_all(free_rows);
        }
        if (!reduce_rows(free_rows)) return false;
        // A few searches cost less than the bidding rounds.
        if (square && free_rows.size() > 10 && !refine_prices(free_rows)) return false;
        if (free_rows.empty()) return true;

        distance_.assign(num_cols_, infinity);
        reached_from_.resize(num_cols_);
        reached_cost_.resize(num_cols_);
        offset_.resize(num_rows_);
        for (int32_t row : free_rows) {
            if (!augment_along_shortest_path(row)) return false;
        }
        return true;
    }

    const std::vector<int32_t>& column_of_row() const { return column_of_row_; }

private:
    static constexpr double infinity = std::numeric_limits<double>::infinity();
    static constexpr int64_t shortlist_size = 8;

    struct Entries {
        const int32_t* cols;
        const double* costs;
        int64_t count;
    };

    // The entry with the smallest reduced cost, and the smallest reduced cost of the others.
    struct Choice {
        int64_t entry;
        double best, second;
    };

    // Shortlists only pay off for rows that are clearly longer.
    bool is_long(int32_t row) const { return offsets_[row + 1] - offsets_[row] > shortlist_size * 3 / 2; }

    Entries all_entries(int32_t row) const
    {
        const int64_t begin = offsets_[row];
        return {cols_ + begin, costs_ + begin, offsets_[row + 1] - begin};
    }

    // All entries of a short row. The shortlist of a long one; `outside_` bounds its other entries.
    Entries cheap_entries(int32_t row)
    {
        if (!is_long(row)) return all_entries(row);
        if (outside_[row] == -infinity) build_shortlist(row);
        const int64_t begin = row * shortlist_size;
        return {&short_cols_[begin], &short_costs_[begin], shortlist_size};
    }

    // Keeps the entries with the smallest reduced costs. Prices only ever fall, which raises reduced
    // costs, so `outside_` stays a lower bound for all the other entries.
    void build_shortlist(int32_t row)
    {
        const Entries entries = all_entries(row);
        // The best entries in increasing order, and one more for the bound.
        double lowest[shortlist_size + 1];
        int64_t position[shortlist_size + 1];
        std::fill_n(lowest, shortlist_size + 1, infinity);
        std::fill_n(position, shortlist_size + 1, 0);
        for (int64_t i = 0; i < entries.count; ++i) {
            const double reduced = entries.costs[i] - price_[entries.cols[i]];
            if (!(reduced < lowest[shortlist_size])) continue;
            int64_t k = shortlist_size;
            for (; k > 0 && reduced < lowest[k - 1]; --k) {
                lowest[k] = lowest[k - 1];
                position[k] = position[k - 1];
            }
            lowest[k] = reduced;
            position[k] = i;
        }
        for (int64_t k = 0; k < shortlist_size; ++k) {
            short_cols_[row * shortlist_size + k] = entries.cols[position[k]];
            short_costs_[row * shortlist_size + k] = lowest[k] == infinity ? infinity : entries.costs[position[k]];
        }
        outside_[row] = lowest[shortlist_size];
    }

    Choice choose(const Entries& entries) const
    {
        Choice choice{-1, infinity, infinity};
        for (int64_t i = 0; i < entries.count; ++i) {
            // Written without branches, which would be hard to predict.
            const double reduced = entries.costs[i] - price_[entries.cols[i]];
            const bool better = reduced < choice.best;
            const double loser = better ? choice.best : reduced;
            choice.entry = better ? i : choice.entry;
            choice.best = better ? reduced : choice.best;
            choice.second = loser < choice.second ? loser : choice.second;
        }
        return choice;
    }

    Choice choose(int32_t row)
    {
        const Choice choice = choose(cheap_entries(row));
        if (choice.second <= outside_[row]) return choice;
        build_shortlist(row);
        return choose(cheap_entries(row));
    }

    void assign(int32_t row, int32_t col, double cost)
    {
        column_of_row_[row] = col;
        cost_of_row_[row] = cost;
        row_of_column_[col] = row;
    }

    void unassign_all(std::vector<int32_t>& free_rows)
    {
        std::fill(column_of_row_.begin(), column_of_row_.end(), -1);
        std::fill(row_of_column_.begin(), row_of_column_.end(), -1);
        free_rows.resize(num_rows_);
        std::iota(free_rows.begin(), free_rows.end(), 0);
    }

    // Column reduction and reduction transfer, as in lap.h; square problems only.
    bool reduce_columns(std::vector<int32_t>& free_rows)
    {
        std::vector<int32_t> cheapest_row(num_cols_);
        std::fill(price_.begin(), price_.end(), infinity);
        for (int32_t row = 0; row < num_rows_; ++row) {
            const Entries entries = all_entries(row);
            for (int64_t i = 0; i < entries.count; ++i) {
                const int32_t col = entries.cols[i];
                if (!(entries.costs[i] < price_[col])) continue;
                price_[col] = entries.costs[i];
                cheapest_row[col] = row;
            }
        }

        std::vector<bool> owns_one_column(num_rows_, true);
        for (int32_t col = num_cols_ - 1; col >= 0; --col) {
            if (price_[col] == infinity) return false;
            const int32_t row = cheapest_row[col];
            if (column_of_row_[row] < 0) {
                assign(row, col, price_[col]);
            } else {
                owns_one_column[row] = false;
            }
        }
        for (int32_t row = 0; row < num_rows_; ++row) {
            if (column_of_row_[row] < 0) {
                free_rows.push_back(row);
            } else if (owns_one_column[row]) {
                const Choice choice = choose(row);
                if (choice.second != infinity) price_[column_of_row_[row]] -= choice.second - choice.best;
            }
        }
        return true;
    }

    // Free rows take turns. Each takes its cheapest column, evicts the owner, and lowers the price as
    // far as its second choice allows. A positive `step` lowers it further, which settles conflicts
    // sooner but leaves the assignment only approximately optimal.
    bool reduce_rows(std::vector<int32_t>& free_rows, double step = 0)
    {
        const size_t budget = 4 * free_rows.size();
        std::vector<int32_t> tied;
        size_t next = 0;
        for (; next < free_rows.size() && next < budget; ++next) {
            const int32_t row = free_rows[next];
            const Choice choice = choose(row);
            if (choice.entry < 0) return false;
            const Entries entries = cheap_entries(row);
            int64_t entry = choice.entry;
            const bool lowers_price = step > 0 || (choice.second > choice.best && choice.second != infinity);
            if (lowers_price) {
                price_[entries.cols[entry]] -= (choice.second != infinity ? choice.second - choice.best : 0) + step;
            } else if (choice.second == choice.best && row_of_column_[entries.cols[entry]] >= 0) {
                // Taking the other cheapest column may avoid the eviction.
                for (++entry; entries.costs[entry] - price_[entries.cols[entry]] != choice.best;) ++entry;
            }
            const int32_t col = entries.cols[entry];
            const int32_t evicted = row_of_column_[col];
            if (evicted >= 0) {
                column_of_row_[evicted] = -1;
                (lowers_price ? free_rows : tied).push_back(evicted);
            }
            assign(row, col, entries.costs[entry]);
        }
        free_rows.erase(free_rows.begin(), free_rows.begin() + next);
        free_rows.insert(free_rows.end(), tied.begin(), tied.end());
        return true;
    }

    // Bids for all columns again with larger steps. If a round leaves many rows without a column, the
    // step is too small to settle their conflicts. Afterwards, smaller steps make the prices more
    // accurate. Only the prices are kept.
    bool refine_prices(std::vector<int32_t>& free_rows)
    {
        double step = typical_gap(free_rows);
        if (!(step > 0 && step < infinity)) return true;
        int settled = 0;
        for (int round = 0; round < 12 && settled < 3; ++round) {
            unassign_all(free_rows);
            if (!reduce_rows(free_rows, step)) return false;
            if (settled > 0 || static_cast<int32_t>(free_rows.size()) <= num_rows_ / 50) {
                ++settled;
                step /= 10;
            } else {
                step *= 4;
            }
        }
        unassign_all(free_rows);
        return reduce_rows(free_rows);
    }

    // The median difference between a row's two cheapest columns, or the next larger one if that is 0.
    double typical_gap(const std::vector<int32_t>& free_rows)
    {
        constexpr int count = 16;
        double gaps[count];
        for (int i = 0; i < count; ++i) {
            const Choice choice = choose(free_rows[i * free_rows.size() / count]);
            gaps[i] = choice.second == infinity ? 0 : choice.second - choice.best;
        }
        std::sort(gaps, gaps + count);
        return *std::find_if(gaps + count / 2, gaps + count - 1, [](double gap) { return gap > 0; });
    }

    // A column in the heap. A negative `col` stands for row ~col: its entries outside the shortlist
    // lie at `distance` or further, so they only matter once the search gets that far.
    struct Open {
        double distance;
        int32_t col;
        bool operator<(const Open& other) const { return distance > other.distance; }  // min-heap
    };

    struct Visit {
        int32_t col;
        double distance;
    };

    // Dijkstra from `start_row` to the nearest free column, then augments the matching along the path
    // and updates the prices. Returns false if no free column can be reached.
    bool augment_along_shortest_path(int32_t start_row)
    {
        heap_.clear();
        reached_.clear();
        visits_.clear();
        free_distance_ = infinity;

        relax(start_row, 0);
        while (!heap_.empty() && heap_.front().distance < free_distance_) {
            const auto [distance, col] = heap_.front();
            std::pop_heap(heap_.begin(), heap_.end());
            heap_.pop_back();
            if (col < 0) {
                relax_entries(~col, offset_[~col], all_entries(~col));
            } else if (distance == distance_[col]) {
                visits_.push_back({col, distance});
                distance_[col] = -infinity;  // Visited columns drop out: nothing is closer.
                const int32_t row = row_of_column_[col];
                relax(row, cost_of_row_[row] - price_[col] - distance);
            }
        }
        if (free_distance_ == infinity) return false;

        for (const Visit& visit : visits_) price_[visit.col] += visit.distance - free_distance_;
        for (int32_t col = free_column_, row = -1; row != start_row;) {
            row = reached_from_[col];
            const int32_t previous = column_of_row_[row];
            assign(row, col, reached_cost_[col]);
            col = previous;
        }
        for (int32_t col : reached_) distance_[col] = infinity;
        return true;
    }

    // Lowers the distances of the row's cheap entries. `offset` is subtracted from its reduced costs.
    void relax(int32_t row, double offset)
    {
        relax_entries(row, offset, cheap_entries(row));
        const double distance = outside_[row] - offset;
        if (distance < free_distance_) {
            offset_[row] = offset;
            push(distance, ~row);
        }
    }

    void relax_entries(int32_t row, double offset, const Entries& entries)
    {
        for (int64_t i = 0; i < entries.count; ++i) {
            const int32_t col = entries.cols[i];
            const double distance = entries.costs[i] - price_[col] - offset;
            if (!((distance < distance_[col]) & (distance < free_distance_))) continue;
            if (distance_[col] == infinity) reached_.push_back(col);
            distance_[col] = distance;
            reached_from_[col] = row;
            reached_cost_[col] = entries.costs[i];
            if (row_of_column_[col] < 0) {
                free_distance_ = distance;
                free_column_ = col;
            } else {
                push(distance, col);
            }
        }
    }

    void push(double distance, int32_t col)
    {
        heap_.push_back({distance, col});
        std::push_heap(heap_.begin(), heap_.end());
    }

    const int64_t* offsets_;
    const int32_t* cols_;
    const double* costs_;
    int32_t num_rows_, num_cols_;

    std::vector<double> price_;
    std::vector<int32_t> row_of_column_, column_of_row_;
    std::vector<double> cost_of_row_;  // cost of the assigned pair

    // Shortlists of the long rows, and a lower bound on the reduced costs of all other entries.
    std::vector<int32_t> short_cols_;
    std::vector<double> short_costs_;
    std::vector<double> outside_;

    // Shortest path search.
    std::vector<double> distance_;       // -inf for visited columns
    std::vector<int32_t> reached_from_;  // the row that reached a column, and the cost of that pair
    std::vector<double> reached_cost_;
    std::vector<double> offset_;
    std::vector<Open> heap_;
    std::vector<int32_t> reached_;
    std::vector<Visit> visits_;
    double free_distance_ = infinity;  // distance of the closest free column
    int32_t free_column_ = -1;
};

}  // namespace assignite
