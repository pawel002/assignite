// Python bindings for the linear assignment solver.

#include <algorithm>
#include <cstdint>
#include <string>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "lap.h"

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

using Matrix = py::array_t<double, py::array::c_style>;
using Vector = py::array_t<double, py::array::c_style>;
using Indices = py::array_t<int64_t, py::array::c_style>;

// LAP on a square float64 matrix, warm-started from the column prices and the assignment of a
// similar one. `prices` receives the optimal prices.
// Internal: used by the QAP solvers, which validate their inputs.
Indices linear_sum_assignment_warm(const Matrix& cost, bool maximize, Vector prices, const Indices& previous)
{
    const int64_t n = cost.shape(0);
    Indices row_ind(n), col_ind(n);
    const double* cost_ptr = cost.data();
    int64_t* row_ptr = row_ind.mutable_data();
    int64_t* col_ptr = col_ind.mutable_data();
    double* prices_ptr = prices.mutable_data();
    std::copy_n(previous.data(), n, col_ptr);
    assignite::LapStatus status;
    {
        py::gil_scoped_release release;
        status = assignite::solve_linear_sum_assignment(cost_ptr, n, n, maximize, row_ptr, col_ptr, prices_ptr);
    }
    if (status != assignite::LapStatus::ok) throw py::value_error("cost matrix is infeasible or invalid");
    return col_ind;
}

}  // namespace

PYBIND11_MODULE(_lap_cpp, m, py::mod_gil_not_used())
{
    // One overload per supported dtype; noconvert() makes pybind11 pick by exact dtype.
    m.def("linear_sum_assignment", &linear_sum_assignment<double>, py::arg("cost_matrix").noconvert(),
          py::arg("maximize") = false);
    m.def("linear_sum_assignment", &linear_sum_assignment<float>, py::arg("cost_matrix").noconvert(),
          py::arg("maximize") = false);

    // noconvert() makes a wrong dtype or layout an error instead of a silent copy, which would
    // lose the updated prices.
    m.def("linear_sum_assignment_warm", &linear_sum_assignment_warm, py::arg("cost").noconvert(), py::arg("maximize"),
          py::arg("prices").noconvert(), py::arg("previous").noconvert());
}
