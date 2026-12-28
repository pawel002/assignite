// A compact solver for small assignment problems, where setting up the general one in lap.h would
// take longer than solving them. The branch and bound in qap.h also uses it to bound its nodes.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "simd.h"

namespace assignite {

// An uninitialized array of fixed size. Short ones need no heap allocation.
template <typename T>
class Buffer {
public:
    static constexpr int64_t inline_size = 64;

    explicit Buffer(int64_t size)
        : heap_(size > inline_size ? new T[size] : nullptr),
          data_(heap_ ? heap_.get() : inline_)
    {
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    T& operator[](int64_t i) { return data_[i]; }
    const T& operator[](int64_t i) const { return data_[i]; }

private:
    std::unique_ptr<T[]> heap_;
    T inline_[inline_size];
    T* data_;
};

// Row and column reduction, then a shortest augmenting path for every row left without a column.
// The workspace can be reused for any problem with up to `max_cols` columns.
template <typename Cost>
class SmallAssignment {
public:
    explicit SmallAssignment(int64_t max_cols)
        : max_cols_(max_cols),
          row_price_(stride(max_cols)),
          col_price_(stride(max_cols)),
          distance_(stride(max_cols)),
          free_penalty_(stride(max_cols)),
          previous_(stride(max_cols)),
          col_of_(stride(max_cols)),
          row_of_(stride(max_cols)),
          visits_(stride(max_cols))
    {
    }
    // The workspace holds nothing worth copying.
    SmallAssignment(const SmallAssignment& other) : SmallAssignment(other.max_cols_) {}

    // Rows of costs are padded with +inf to whole packs.
    static int64_t stride(int64_t cols) { return (cols + simd::lanes - 1) / simd::lanes * simd::lanes; }

    // Finds optimal prices for rows <= cols: cost[i][j] >= row_price(i) + col_price(j), with
    // equality in the optimal assignment, whose cost is the sum of all prices. That sum grows with
    // every step; the search stops early once it reaches `limit`. Returns the sum, which is +inf
    // if the problem is infeasible.
    Cost solve(const Cost* cost, int64_t rows, int64_t cols, Cost limit = infinity)
    {
        cost_ = cost;
        stride_ = stride(cols);
        Cost total = 0;

        std::fill_n(&distance_[0], stride_, infinity);
        for (int64_t i = 0; i < rows; ++i) {
            Pack smallest = simd::broadcast(infinity);
            for (int64_t j = 0; j < stride_; j += simd::lanes) smallest = simd::min(simd::load(row(i) + j), smallest);
            row_price_[i] = simd::reduce_min(smallest);
            total += row_price_[i];
            col_of_[i] = -1;
            const Pack price = simd::broadcast(row_price_[i]);
            for (int64_t j = 0; j < stride_; j += simd::lanes) {
                simd::update_min(simd::load(row(i) + j) - price, static_cast<Index>(i), &distance_[j], &previous_[j]);
            }
        }
        if (!(total < infinity)) return infinity;  // a row without finite costs

        std::fill_n(&col_price_[0], stride_, Cost(0));
        std::fill_n(&free_penalty_[0], stride_, Cost(0));
        for (int64_t j = 0; j < cols; ++j) {
            row_of_[j] = -1;
            // Columns can only be reduced if all of them get a row. Otherwise their price stays 0.
            if (rows == cols) {
                if (distance_[j] == infinity) return infinity;
                col_price_[j] = distance_[j];
                total += distance_[j];
            } else if (distance_[j] != 0) {
                continue;
            }
            const Index cheapest = previous_[j];
            if (col_of_[cheapest] < 0) assign(cheapest, j);
        }
        for (int64_t i = 0; i < rows && total < limit; ++i) {
            if (col_of_[i] < 0) total += augment(i);
        }
        return total;
    }

    Cost row_price(int64_t i) const { return row_price_[i]; }
    Cost col_price(int64_t j) const { return col_price_[j]; }
    int64_t column_of(int64_t i) const { return col_of_[i]; }

private:
    using Pack = simd::Pack<Cost>;
    using Index = simd::Index<Cost>;

    static constexpr Cost infinity = std::numeric_limits<Cost>::infinity();

    const Cost* row(int64_t i) const { return cost_ + i * stride_; }

    void assign(int64_t i, int64_t j)
    {
        col_of_[i] = static_cast<Index>(j);
        row_of_[j] = static_cast<Index>(i);
        free_penalty_[j] = infinity;
    }

    // Assigns row `start` along a shortest path to a free column; returns the path's length.
    Cost augment(int64_t start)
    {
        std::fill_n(&distance_[0], stride_, infinity);
        int64_t num_visits = 0;
        relax(start, 0);
        // Among equally close columns a free one ends the search, which matters when costs tie.
        while (closest_ < closest_free_) {
            int64_t col = 0;
            while (simd::reduce_min(simd::load(&distance_[col])) != closest_) col += simd::lanes;
            col += simd::find_lane(&distance_[col], closest_);
            visits_[num_visits++] = {col, closest_, col_price_[col]};
            distance_[col] = infinity;
            col_price_[col] = -infinity;  // drops out of the following relaxations
            relax(row_of_[col], closest_);
        }
        const Cost length = closest_free_;
        if (!(length < infinity)) return infinity;  // also NaN, which extreme costs can cause

        row_price_[start] += length;
        for (int64_t k = 0; k < num_visits; ++k) {
            const auto [col, distance, price] = visits_[k];
            row_price_[row_of_[col]] += length - distance;
            col_price_[col] = price - (length - distance);
        }
        int64_t col = 0;
        while (distance_[col] + free_penalty_[col] != length) ++col;
        while (true) {
            const int64_t i = previous_[col], next = col_of_[i];
            assign(i, col);
            if (i == start) return length;
            col = next;
        }
    }

    void relax(int64_t i, Cost distance)
    {
        const Pack base = simd::broadcast(distance - row_price_[i]);
        Pack closest = simd::broadcast(infinity), closest_free = closest;
        for (int64_t j = 0; j < stride_; j += simd::lanes) {
            simd::update_min(simd::load(row(i) + j) - simd::load(&col_price_[j]) + base, static_cast<Index>(i),
                             &distance_[j], &previous_[j]);
            const Pack updated = simd::load(&distance_[j]);
            closest = simd::min(updated, closest);
            closest_free = simd::min(updated + simd::load(&free_penalty_[j]), closest_free);
        }
        closest_ = simd::reduce_min(closest);
        closest_free_ = simd::reduce_min(closest_free);
    }

    struct Visit {
        int64_t col;
        Cost distance, price;
    };

    int64_t max_cols_;
    const Cost* cost_ = nullptr;
    int64_t stride_ = 0;
    Buffer<Cost> row_price_, col_price_;
    Buffer<Cost> distance_;
    Buffer<Cost> free_penalty_;  // 0 for free columns, +inf otherwise
    Buffer<Index> previous_;     // the row that reached each column
    Buffer<Index> col_of_, row_of_;
    Buffer<Visit> visits_;
    Cost closest_ = 0, closest_free_ = 0;  // smallest distances of all columns and of the free ones
};

}  // namespace assignite
