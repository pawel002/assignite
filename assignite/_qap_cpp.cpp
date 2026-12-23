// Python bindings for the quadratic assignment kernels.
//
// Internal: the Python layer (_qap.py) validates every input. noconvert() makes a wrong dtype
// or layout an error instead of a silent copy, which would lose the in-place updates.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "qap.h"

namespace py = pybind11;

namespace {

using Matrix = py::array_t<double, py::array::c_style>;
using Indices = py::array_t<int64_t, py::array::c_style>;

assignite::qap::Problem make_problem(const Matrix& A, const Matrix& B, const std::optional<Matrix>& linear)
{
    return {A.shape(0), A.data(), B.data(), linear ? linear->data() : nullptr};
}

// Exact optimum over all permutations; returns (perm, value).
py::tuple brute_force(const Matrix& A, const Matrix& B, const std::optional<Matrix>& linear, int num_threads)
{
    const assignite::qap::Problem problem = make_problem(A, B, linear);
    Indices perm(problem.n);
    int64_t* perm_ptr = perm.mutable_data();
    double value;
    {
        py::gil_scoped_release release;
        value = assignite::qap::brute_force(problem, perm_ptr, num_threads);
    }
    return py::make_tuple(perm, value);
}

// Relabelings of the values, one per row, that change neither B nor the linear term.
Indices value_symmetries(const Matrix& B, const std::optional<Matrix>& linear)
{
    const assignite::qap::Problem problem = make_problem(B, B, linear);
    std::vector<int64_t> found;
    {
        py::gil_scoped_release release;
        found = assignite::qap::SymmetryFinder(problem).find();
    }
    const py::ssize_t n = problem.n, count = static_cast<py::ssize_t>(found.size()) / n;
    Indices rows(std::vector<py::ssize_t>{count, n});
    std::copy(found.begin(), found.end(), rows.mutable_data());
    return rows;
}

// Exact optimum by branch and bound, starting from the solution in `perm` (updated in place).
// Returns (value, number of branching nodes).
py::tuple branch_and_bound(const Matrix& A, const Matrix& B, const std::optional<Matrix>& linear,
                           const Indices& symmetries, Indices perm, int num_threads)
{
    const std::vector<int64_t> relabelings(symmetries.data(), symmetries.data() + symmetries.size());
    const assignite::qap::Problem problem = make_problem(A, B, linear);
    int64_t* perm_ptr = perm.mutable_data();
    int64_t nodes = 0;
    double value;
    {
        py::gil_scoped_release release;
        value = assignite::qap::branch_and_bound(problem, relabelings, perm_ptr, num_threads, nodes);
    }
    return py::make_tuple(value, nodes);
}

// Makes up to `max_moves` improving swaps in `perm`, given the transposes of A and B and the
// gradient at `perm`. Returns the number of swaps.
int64_t local_search(const Matrix& A, const Matrix& B, const Matrix& At, const Matrix& Bt, const Matrix& gradient,
                     Indices perm, int64_t max_moves, double tolerance)
{
    const assignite::qap::Problem problem = make_problem(A, B, std::nullopt);
    int64_t* perm_ptr = perm.mutable_data();
    py::gil_scoped_release release;
    return assignite::qap::LocalSearch(problem, At.data(), Bt.data(), gradient.data(), perm_ptr)
        .run(max_moves, tolerance);
}

// One Frank-Wolfe step of FAQ, updating P and gradient in place; returns (alpha, step norm).
py::tuple faq_step(Matrix P, Matrix gradient, const Matrix& gradient_at_q, const Indices& cols, bool maximize)
{
    double step_norm;
    const double alpha = assignite::qap::faq_step(P.shape(0), P.mutable_data(), gradient.mutable_data(),
                                                  gradient_at_q.data(), cols.data(), maximize, step_norm);
    return py::make_tuple(alpha, step_norm);
}

}  // namespace

PYBIND11_MODULE(_qap_cpp, m, py::mod_gil_not_used())
{
    m.def("brute_force", &brute_force, py::arg("A").noconvert(), py::arg("B").noconvert(),
          py::arg("linear").noconvert(), py::arg("num_threads"));
    m.def("value_symmetries", &value_symmetries, py::arg("B").noconvert(), py::arg("linear").noconvert());
    m.def("branch_and_bound", &branch_and_bound, py::arg("A").noconvert(), py::arg("B").noconvert(),
          py::arg("linear").noconvert(), py::arg("symmetries").noconvert(), py::arg("perm").noconvert(),
          py::arg("num_threads"));
    m.def("local_search", &local_search, py::arg("A").noconvert(), py::arg("B").noconvert(), py::arg("At").noconvert(),
          py::arg("Bt").noconvert(), py::arg("gradient").noconvert(), py::arg("perm").noconvert(), py::arg("max_moves"),
          py::arg("tolerance"));
    m.def("faq_step", &faq_step, py::arg("P").noconvert(), py::arg("gradient").noconvert(),
          py::arg("gradient_at_q").noconvert(), py::arg("cols").noconvert(), py::arg("maximize"));
}
