// Python bindings for the assignment solvers.

#include <algorithm>
#include <cstdint>
#include <string>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "rectangular_lsap.h"

namespace py = pybind11;

namespace {

using CostArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

py::tuple linear_sum_assignment(const CostArray& cost, bool maximize)
{
    if (cost.ndim() != 2) {
        throw py::value_error("expected a matrix (2-D array), got a " +
                              std::to_string(cost.ndim()) + " array");
    }

    const py::ssize_t num_rows = cost.shape(0);
    const py::ssize_t num_cols = cost.shape(1);
    const py::ssize_t num_assigned = std::min(num_rows, num_cols);

    py::array_t<int64_t> row_ind(num_assigned);
    py::array_t<int64_t> col_ind(num_assigned);

    // The solver takes a non-const pointer but never writes to the input.
    double* cost_ptr = const_cast<double*>(cost.data());
    int64_t* row_ptr = row_ind.mutable_data();
    int64_t* col_ptr = col_ind.mutable_data();

    int ret;
    {
        py::gil_scoped_release release;
        ret = solve_rectangular_linear_sum_assignment(
            num_rows, num_cols, cost_ptr, maximize, row_ptr, col_ptr);
    }

    if (ret == RECTANGULAR_LSAP_INFEASIBLE) {
        throw py::value_error("cost matrix is infeasible");
    }
    if (ret == RECTANGULAR_LSAP_INVALID) {
        throw py::value_error("matrix contains invalid numeric entries");
    }

    return py::make_tuple(row_ind, col_ind);
}

}  // namespace

PYBIND11_MODULE(_assignment_cpp, m, py::mod_gil_not_used())
{
    m.def("linear_sum_assignment", &linear_sum_assignment,
          py::arg("cost_matrix"), py::arg("maximize") = false);
}
