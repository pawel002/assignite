// Python bindings for the assignment solvers.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "lap_solver.h"
#include "qap.h"

namespace py = pybind11;

namespace {

template <typename Cost>
using CostArray = py::array_t<Cost, py::array::c_style>;

template <typename Cost>
py::tuple linear_sum_assignment(const CostArray<Cost>& cost, bool maximize)
{
    if (cost.ndim() != 2) {
        throw py::value_error("expected a matrix (2-D array), got a " + std::to_string(cost.ndim()) + " array");
    }

    const py::ssize_t num_rows = cost.shape(0);
    const py::ssize_t num_cols = cost.shape(1);
    const py::ssize_t num_assigned = std::min(num_rows, num_cols);

    py::array_t<int64_t> row_ind(num_assigned);
    py::array_t<int64_t> col_ind(num_assigned);

    const Cost* cost_ptr = cost.data();
    int64_t* row_ptr = row_ind.mutable_data();
    int64_t* col_ptr = col_ind.mutable_data();

    assignite::LapStatus status;
    {
        py::gil_scoped_release release;
        status = assignite::solve_linear_sum_assignment(cost_ptr, num_rows, num_cols, maximize, row_ptr, col_ptr);
    }

    if (status == assignite::LapStatus::infeasible) {
        throw py::value_error("cost matrix is infeasible");
    }
    if (status == assignite::LapStatus::invalid) {
        throw py::value_error("matrix contains invalid numeric entries");
    }
    return py::make_tuple(row_ind, col_ind);
}

// ---- Internal helpers for the quadratic assignment solvers (inputs validated in Python). ----

using Matrix = py::array_t<double, py::array::c_style>;
using Indices = py::array_t<int64_t, py::array::c_style>;
using Vector = py::array_t<double, py::array::c_style>;

// LAP on a square float64 matrix, warm-started from `prices`, which receives the optimal ones.
Indices linear_sum_assignment_warm(const Matrix& cost, bool maximize, Vector prices)
{
    const int64_t n = cost.shape(0);
    Indices row_ind(n), col_ind(n);
    const double* cost_ptr = cost.data();
    int64_t* row_ptr = row_ind.mutable_data();
    int64_t* col_ptr = col_ind.mutable_data();
    double* prices_ptr = prices.mutable_data();
    assignite::LapStatus status;
    {
        py::gil_scoped_release release;
        status = assignite::solve_linear_sum_assignment(cost_ptr, n, n, maximize, row_ptr, col_ptr, prices_ptr);
    }
    if (status != assignite::LapStatus::ok) throw py::value_error("cost matrix is infeasible or invalid");
    return col_ind;
}

assignite::qap::Problem make_problem(const Matrix& A, const Matrix& B, const std::optional<Matrix>& linear)
{
    return {A.shape(0), A.data(), B.data(), linear ? linear->data() : nullptr};
}

py::tuple qap_brute_force(const Matrix& A, const Matrix& B, const std::optional<Matrix>& linear, int num_threads)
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

// Exact optimum by branch and bound, starting from the solution in `perm` (updated in place).
// Returns (value, number of branching nodes).
py::tuple qap_branch_and_bound(const Matrix& A, const Matrix& B, const std::optional<Matrix>& linear, Indices perm,
                               int num_threads)
{
    const assignite::qap::Problem problem = make_problem(A, B, linear);
    int64_t* perm_ptr = perm.mutable_data();
    int64_t nodes = 0;
    double value;
    {
        py::gil_scoped_release release;
        value = assignite::qap::branch_and_bound(problem, perm_ptr, num_threads, nodes);
    }
    return py::make_tuple(value, nodes);
}

// Improves `perm` in place by 2-exchange local search; returns the objective value.
double qap_local_search(const Matrix& A, const Matrix& B, const std::optional<Matrix>& linear, Indices perm,
                        int64_t max_moves)
{
    const assignite::qap::Problem problem = make_problem(A, B, linear);
    int64_t* perm_ptr = perm.mutable_data();
    py::gil_scoped_release release;
    assignite::qap::LocalSearch search(problem);
    return search.run(perm_ptr, max_moves);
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

PYBIND11_MODULE(_assignment_cpp, m, py::mod_gil_not_used())
{
    // One overload per supported dtype; noconvert() makes pybind11 pick by exact dtype.
    m.def("linear_sum_assignment", &linear_sum_assignment<double>,
          py::arg("cost_matrix").noconvert(), py::arg("maximize") = false);
    m.def("linear_sum_assignment", &linear_sum_assignment<float>,
          py::arg("cost_matrix").noconvert(), py::arg("maximize") = false);

    // Internal helpers. noconvert() makes a wrong dtype or layout an error instead of a silent
    // copy, which would lose the in-place updates.
    m.def("linear_sum_assignment_warm", &linear_sum_assignment_warm, py::arg("cost").noconvert(),
          py::arg("maximize"), py::arg("prices").noconvert());
    m.def("qap_brute_force", &qap_brute_force, py::arg("A").noconvert(), py::arg("B").noconvert(),
          py::arg("linear").noconvert(), py::arg("num_threads"));
    m.def("qap_branch_and_bound", &qap_branch_and_bound, py::arg("A").noconvert(), py::arg("B").noconvert(),
          py::arg("linear").noconvert(), py::arg("perm").noconvert(), py::arg("num_threads"));
    m.def("qap_local_search", &qap_local_search, py::arg("A").noconvert(), py::arg("B").noconvert(),
          py::arg("linear").noconvert(), py::arg("perm").noconvert(), py::arg("max_moves"));
    m.def("faq_step", &faq_step, py::arg("P").noconvert(), py::arg("gradient").noconvert(),
          py::arg("gradient_at_q").noconvert(), py::arg("cols").noconvert(), py::arg("maximize"));
}
