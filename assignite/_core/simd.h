// A small fixed-width vector type for the solver's hot loops.
//
// GCC and Clang map `Pack<T>` to native vector registers (NEON, SSE, AVX); other compilers get a
// plain array, which keeps the code correct and leaves vectorization to the optimizer.
#pragma once

#include <cstdint>
#include <type_traits>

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

template <>
struct PackOf<int64_t> {
    typedef int64_t type __attribute__((vector_size(lanes * sizeof(int64_t)), aligned(sizeof(int64_t))));
};

template <>
struct PackOf<int32_t> {
    typedef int32_t type __attribute__((vector_size(lanes * sizeof(int32_t)), aligned(sizeof(int32_t))));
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

// The signed integer as wide as T, so masks and indices need no conversion.
template <typename T>
using Index = std::conditional_t<sizeof(T) == 8, int64_t, int32_t>;

// Updates running minima and the owners of their values, retaining the first owner on ties.
template <typename T>
inline void update_min(Pack<T> value, Index<T> owner, T* minima, Index<T>* owners)
{
    const auto minimum = load(minima);
    const auto better = value < minimum;
    store<Index<T>>(owners, better ? broadcast(owner) : load(owners));
    store(minima, min(value, minimum));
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

    friend Pack operator*(Pack a, Pack b)
    {
        for (int64_t i = 0; i < lanes; ++i) a.value[i] *= b.value[i];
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
using Index = std::conditional_t<sizeof(T) == 8, int64_t, int32_t>;

template <typename T>
inline void update_min(Pack<T> value, Index<T> owner, T* minima, Index<T>* owners)
{
    for (int64_t i = 0; i < lanes; ++i) {
        if (value.value[i] < minima[i]) {
            minima[i] = value.value[i];
            owners[i] = owner;
        }
    }
}

#endif

// The first lane holding `value`, without branches: its position is unpredictable.
template <typename T>
inline int64_t find_lane(const T* values, T value)
{
    int64_t found = 0;
    for (int64_t lane = lanes - 1; lane >= 0; --lane) found = values[lane] == value ? lane : found;
    return found;
}

}  // namespace assignite::simd
