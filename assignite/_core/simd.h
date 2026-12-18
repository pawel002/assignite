// A small fixed-width vector type for the solver's hot loops.
//
// GCC and Clang map `Pack<T>` to native vector registers (NEON, SSE, AVX); other compilers get a
// plain array, which keeps the code correct and leaves vectorization to the optimizer.
#pragma once

#include <cstdint>

namespace assignite::simd {

// Eight lanes measured best for both float and double: enough independent work to hide the
// latency of the running minimum without spending too long in horizontal reductions.
inline constexpr int64_t lanes = 8;

#if (defined(__GNUC__) || defined(__clang__)) && !defined(ASSIGNITE_PORTABLE_SIMD)

template <typename T>
struct PackOf;

template <>
struct PackOf<double> {
    typedef double type __attribute__((vector_size(lanes * sizeof(double)), aligned(sizeof(double))));
};

template <>
struct PackOf<float> {
    typedef float type __attribute__((vector_size(lanes * sizeof(float)), aligned(sizeof(float))));
};

template <typename T>
using Pack = typename PackOf<T>::type;

template <typename T>
inline Pack<T> load(const T* values)
{
    return *reinterpret_cast<const Pack<T>*>(values);
}

template <typename T>
inline void store(T* values, Pack<T> pack)
{
    *reinterpret_cast<Pack<T>*>(values) = pack;
}

template <typename T>
inline Pack<T> broadcast(T value)
{
    return Pack<T>{} + value;
}

template <typename P>
inline P min(P a, P b)
{
#if defined(__clang__)
    return __builtin_elementwise_min(a, b);
#else
    return a < b ? a : b;
#endif
}

template <typename P>
inline P max(P a, P b)
{
#if defined(__clang__)
    return __builtin_elementwise_max(a, b);
#else
    return a < b ? b : a;
#endif
}

template <typename P>
inline auto reduce_min(P pack)
{
#if defined(__clang__)
    return __builtin_reduce_min(pack);
#else
    auto smallest = pack[0];
    for (int64_t i = 1; i < lanes; ++i) smallest = pack[i] < smallest ? pack[i] : smallest;
    return smallest;
#endif
}

template <typename P>
inline auto lane(P pack, int64_t index)
{
    return pack[index];
}

// Update column minima and their owners together, retaining the first owner on ties.
template <typename T>
inline void update_min(const T* costs, int64_t row, T* prices, int64_t* owners)
{
    using Indices = int64_t __attribute__((vector_size(lanes * sizeof(int64_t)), aligned(sizeof(int64_t)), may_alias));
    const auto cost = load(costs), price = load(prices);
    const auto better = __builtin_convertvector(cost < price, Indices);
    auto& owner = *reinterpret_cast<Indices*>(owners);
    owner = better ? (Indices{} + row) : owner;
    store(prices, min(cost, price));
}

#else  // Portable fallback.

template <typename T>
struct Pack {
    T value[lanes];

    friend Pack operator+(Pack a, Pack b)
    {
        for (int64_t i = 0; i < lanes; ++i) a.value[i] += b.value[i];
        return a;
    }

    friend Pack operator-(Pack a, Pack b)
    {
        for (int64_t i = 0; i < lanes; ++i) a.value[i] -= b.value[i];
        return a;
    }
};

template <typename T>
inline Pack<T> load(const T* values)
{
    Pack<T> pack;
    for (int64_t i = 0; i < lanes; ++i) pack.value[i] = values[i];
    return pack;
}

template <typename T>
inline void store(T* values, Pack<T> pack)
{
    for (int64_t i = 0; i < lanes; ++i) values[i] = pack.value[i];
}

template <typename T>
inline Pack<T> broadcast(T value)
{
    Pack<T> pack;
    for (int64_t i = 0; i < lanes; ++i) pack.value[i] = value;
    return pack;
}

template <typename T>
inline Pack<T> min(Pack<T> a, Pack<T> b)
{
    for (int64_t i = 0; i < lanes; ++i) a.value[i] = b.value[i] < a.value[i] ? b.value[i] : a.value[i];
    return a;
}

template <typename T>
inline Pack<T> max(Pack<T> a, Pack<T> b)
{
    for (int64_t i = 0; i < lanes; ++i) a.value[i] = a.value[i] < b.value[i] ? b.value[i] : a.value[i];
    return a;
}

template <typename T>
inline T reduce_min(Pack<T> pack)
{
    T smallest = pack.value[0];
    for (int64_t i = 1; i < lanes; ++i) smallest = pack.value[i] < smallest ? pack.value[i] : smallest;
    return smallest;
}

template <typename T>
inline T lane(Pack<T> pack, int64_t index)
{
    return pack.value[index];
}

template <typename T>
inline void update_min(const T* costs, int64_t row, T* prices, int64_t* owners)
{
    for (int64_t i = 0; i < lanes; ++i) {
        if (costs[i] < prices[i]) {
            prices[i] = costs[i];
            owners[i] = row;
        }
    }
}

#endif

}  // namespace assignite::simd
