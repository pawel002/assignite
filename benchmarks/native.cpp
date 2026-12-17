// Optional ASV timers. Keep Python dispatch and output allocation outside the clock.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <stdexcept>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "lap.h"
#include "qap.h"

namespace py = pybind11;

namespace {

template <typename T>
using Matrix = py::array_t<T, py::array::c_style>;

template <typename Solve>
double seconds_per_call(int repeats, Solve solve)
{
    if (repeats < 1) throw py::value_error("repeats must be positive");
    py::gil_scoped_release release;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int i = 0; i < repeats; ++i) solve();
    return std::chrono::duration<double>(Clock::now() - start).count() / repeats;
}

template <typename T>
py::tuple lap(const Matrix<T>& cost, int repeats)
{
    if (cost.ndim() != 2) throw py::value_error("expected a matrix");
    const int64_t rows = cost.shape(0), cols = cost.shape(1);
    py::array_t<int64_t> r(std::min(rows, cols)), c(std::min(rows, cols));
    const T* data = cost.data();
    int64_t* ri = r.mutable_data();
    int64_t* ci = c.mutable_data();
    const double seconds = seconds_per_call(repeats, [&] {
        if (assignite::solve_linear_sum_assignment(data, rows, cols, false, ri, ci) != assignite::LapStatus::ok)
            throw std::runtime_error("LAP benchmark failed");
    });
    return py::make_tuple(seconds, r, c);
}

py::tuple qap(const Matrix<double>& A, const Matrix<double>& B, bool branch, int repeats)
{
    if (A.ndim() != 2 || B.ndim() != 2 || A.shape(0) == 0 || A.shape(0) != A.shape(1) || A.shape(0) != B.shape(0) ||
        A.shape(0) != B.shape(1))
        throw py::value_error("expected two equally sized nonempty square matrices");
    const int64_t n = A.shape(0);
    const assignite::qap::Problem problem{n, A.data(), B.data(), nullptr};
    py::array_t<int64_t> cols(n);
    int64_t* perm = cols.mutable_data();
    const double seconds = seconds_per_call(repeats, [&] {
        if (branch) {
            // Each search overwrites its starting permutation.
            std::iota(perm, perm + n, 0);
            int64_t nodes = 0;
            assignite::qap::branch_and_bound(problem, perm, 1, nodes);
        } else {
            assignite::qap::brute_force(problem, perm, 1);
        }
    });
    return py::make_tuple(seconds, cols);
}

}  // namespace

PYBIND11_MODULE(_benchmark_cpp, m, py::mod_gil_not_used())
{
    m.def("lap", &lap<double>, py::arg("cost").noconvert(), py::arg("repeats"));
    m.def("lap", &lap<float>, py::arg("cost").noconvert(), py::arg("repeats"));
    m.def("qap", &qap, py::arg("A").noconvert(), py::arg("B").noconvert(), py::arg("branch"), py::arg("repeats"));
}
