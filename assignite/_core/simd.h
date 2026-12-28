// A small fixed-width vector type for the solver's hot loops.
//
// `Pack<T>` maps to native vector registers (NEON, SSE, AVX) with GCC and Clang; other compilers
// get a plain array, which keeps the code correct and leaves vectorization to the optimizer.
#pragma once

#include <cstdint>
#include <type_traits>

namespace assignite::simd {

// Eight lanes measured best for both float and double: enough independent work to hide the
// latency of the running minimum without spending too long in horizontal reductions.
inline constexpr int64_t lanes = 8;

#if defined(__clang__) && !defined(ASSIGNITE_PORTABLE_SIMD)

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

// The built-in minima and maxima skip NaN like fmin. ARM has instructions for that, but x86-64 has
// to test for NaN separately, so it compares and selects. min() then returns `b` if either value is
// NaN, which costs near the largest number can cause. Running minima must therefore be passed as `b`.
template <typename P>
inline P min(P a, P b)
{
#if defined(__x86_64__)
    return a < b ? a : b;
#else
    return __builtin_elementwise_min(a, b);
#endif
}

template <typename P>
inline P max(P a, P b)
{
#if defined(__x86_64__)
    return a < b ? b : a;
#else
    return __builtin_elementwise_max(a, b);
#endif
}

template <typename P>
inline auto reduce_min(P pack)
{
#if defined(__x86_64__)
    auto smallest = pack[0];
    for (int64_t i = 1; i < lanes; ++i) smallest = pack[i] < smallest ? pack[i] : smallest;
    return smallest;
#else
    return __builtin_reduce_min(pack);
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

#else  // A pack as an array of parts.

// GCC lowers comparisons and selects on vectors wider than a register to scalar code, so here a
// pack is made of register-sized vectors. Other compilers use single values as parts, which
// leaves vectorization to the optimizer.
template <typename T>
struct PartOf {
    using type = T;
};

#if defined(__GNUC__) && !defined(ASSIGNITE_PORTABLE_SIMD)
#if defined(__AVX__)
#define ASSIGNITE_REGISTER_BYTES 32
#else
#define ASSIGNITE_REGISTER_BYTES 16
#endif
#define ASSIGNITE_PART(T)                                                                          \
    template <>                                                                                    \
    struct PartOf<T> {                                                                             \
        typedef T type __attribute__((vector_size(ASSIGNITE_REGISTER_BYTES), aligned(sizeof(T)))); \
    }
ASSIGNITE_PART(double);
ASSIGNITE_PART(float);
ASSIGNITE_PART(int64_t);
ASSIGNITE_PART(int32_t);
#undef ASSIGNITE_PART
#undef ASSIGNITE_REGISTER_BYTES
#endif

template <typename T>
struct Pack {
    using Part = typename PartOf<T>::type;
    static constexpr int64_t width = sizeof(Part) / sizeof(T);
    static constexpr int64_t parts = lanes / width;
    Part part[parts];

    friend Pack operator+(Pack a, Pack b)
    {
        for (int64_t i = 0; i < parts; ++i) a.part[i] = a.part[i] + b.part[i];
        return a;
    }

    friend Pack operator-(Pack a, Pack b)
    {
        for (int64_t i = 0; i < parts; ++i) a.part[i] = a.part[i] - b.part[i];
        return a;
    }

    friend Pack operator*(Pack a, Pack b)
    {
        for (int64_t i = 0; i < parts; ++i) a.part[i] = a.part[i] * b.part[i];
        return a;
    }
};

template <typename T>
inline Pack<T> load(const T* values)
{
    Pack<T> pack;
    for (int64_t i = 0; i < pack.parts; ++i)
        pack.part[i] = *reinterpret_cast<const typename Pack<T>::Part*>(values + i * pack.width);
    return pack;
}

template <typename T>
inline void store(T* values, Pack<T> pack)
{
    for (int64_t i = 0; i < pack.parts; ++i)
        *reinterpret_cast<typename Pack<T>::Part*>(values + i * pack.width) = pack.part[i];
}

template <typename T>
inline Pack<T> broadcast(T value)
{
    Pack<T> pack;
    for (int64_t i = 0; i < pack.parts; ++i) pack.part[i] = typename Pack<T>::Part{} + value;
    return pack;
}

template <typename T>
inline Pack<T> min(Pack<T> a, Pack<T> b)
{
    for (int64_t i = 0; i < a.parts; ++i) a.part[i] = a.part[i] < b.part[i] ? a.part[i] : b.part[i];
    return a;
}

template <typename T>
inline Pack<T> max(Pack<T> a, Pack<T> b)
{
    for (int64_t i = 0; i < a.parts; ++i) a.part[i] = a.part[i] < b.part[i] ? b.part[i] : a.part[i];
    return a;
}

template <typename T>
inline T lane(Pack<T> pack, int64_t index)
{
    T values[lanes];
    store(values, pack);
    return values[index];
}

template <typename T>
inline T reduce_min(Pack<T> pack)
{
    for (int64_t i = 1; i < pack.parts; ++i) pack.part[0] = pack.part[i] < pack.part[0] ? pack.part[i] : pack.part[0];
    T values[pack.width];
    *reinterpret_cast<typename Pack<T>::Part*>(values) = pack.part[0];
    T smallest = values[0];
    for (int64_t i = 1; i < pack.width; ++i) smallest = values[i] < smallest ? values[i] : smallest;
    return smallest;
}

// The signed integer as wide as T, so masks and indices need no conversion.
template <typename T>
using Index = std::conditional_t<sizeof(T) == 8, int64_t, int32_t>;

// Updates running minima and the owners of their values, retaining the first owner on ties.
template <typename T>
inline void update_min(Pack<T> value, Index<T> owner, T* minima, Index<T>* owners)
{
    const Pack<T> minimum = load(minima);
    Pack<Index<T>> kept = load(owners);
    const Pack<Index<T>> taken = broadcast(owner);
    for (int64_t i = 0; i < value.parts; ++i)
        kept.part[i] = value.part[i] < minimum.part[i] ? taken.part[i] : kept.part[i];
    store(owners, kept);
    store(minima, min(value, minimum));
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
