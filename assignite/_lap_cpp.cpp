// Python bindings for the linear assignment solvers.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "lap.h"
#include "sparse_lap.h"

namespace py = pybind11;

namespace {

// An uninitialized index array. The pybind11 constructor also builds shape and stride vectors, which
// adds noticeably to the time of a tiny problem.
py::array_t<int64_t> make_indices(py::ssize_t size)
{
    const auto& numpy = py::detail::npy_api::get();
    PyObject* array = numpy.PyArray_NewFromDescr_(numpy.PyArray_Type_, py::dtype::of<int64_t>().release().ptr(), 1,
                                                  &size, nullptr, nullptr, 0, nullptr);
    if (!array) throw py::error_already_set();
    return py::reinterpret_steal<py::array_t<int64_t>>(array);
}

// Smaller problems keep the GIL. They finish within about two microseconds, too soon for other
// threads to gain from it, and releasing it takes a noticeable part of that time.
constexpr py::ssize_t release_gil_above = 256;

template <typename Cost>
py::tuple solve(py::array cost, bool maximize)
{
    // pybind11 would check this, too, but takes longer than solving a tiny problem.
    constexpr int flags = py::array::c_style | py::detail::npy_api::NPY_ARRAY_ALIGNED_;
    if (!cost.dtype().is(py::dtype::of<Cost>()) || (cost.flags() & flags) != flags) {
        cost = py::array_t<Cost, flags>(cost);
    }

    const py::ssize_t num_rows = cost.shape(0);
    const py::ssize_t num_cols = cost.shape(1);
    const py::ssize_t num_assigned = std::min(num_rows, num_cols);

    py::array_t<int64_t> row_ind = make_indices(num_assigned);
    py::array_t<int64_t> col_ind = make_indices(num_assigned);

    const Cost* cost_ptr = static_cast<const Cost*>(cost.data());
    int64_t* row_ptr = row_ind.mutable_data();
    int64_t* col_ptr = col_ind.mutable_data();

    assignite::LapStatus status;
    {
        std::optional<py::gil_scoped_release> release;
        if (cost.size() > release_gil_above) release.emplace();
        status = assignite::solve_linear_sum_assignment(cost_ptr, num_rows, num_cols, maximize, row_ptr, col_ptr);
    }

    if (status == assignite::LapStatus::infeasible) {
        throw py::value_error("cost matrix is infeasible");
    }
    if (status == assignite::LapStatus::invalid) {
        throw py::value_error("matrix contains invalid numeric entries");
    }
    return py::make_tuple(std::move(row_ind), std::move(col_ind));
}

// Accepts anything array-like. Costs are solved as float32 if they have that type and as float64
// otherwise, which must be a safe cast.
py::tuple linear_sum_assignment(const py::object& cost_matrix, bool maximize)
{
    const py::array cost(cost_matrix);
    if (cost.ndim() != 2) {
        throw py::value_error("expected a matrix (2-D array), got a " + std::to_string(cost.ndim()) + " array");
    }
    if (cost.dtype().num() == py::dtype::of<float>().num()) return solve<float>(cost, maximize);
    return solve<double>(cost, maximize);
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

// Assigns every row of a CSR matrix with num_rows <= num_cols and returns the column of each row.
// The indices are only checked for memory safety, since the matrix may have been modified.
Indices solve_sparse(const Indices& offsets,
                     const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& cols, const Vector& costs,
                     int32_t num_rows, int32_t num_cols)
{
    const int64_t* offsets_ptr = offsets.data();
    const int32_t* cols_ptr = cols.data();
    const double* costs_ptr = costs.data();
    Indices col_ind(num_rows);
    int64_t* col_ptr = col_ind.mutable_data();
    if (offsets.size() != num_rows + int64_t{1} || offsets_ptr[0] != 0 ||
        offsets_ptr[num_rows] > std::min(cols.size(), costs.size()) ||
        !std::is_sorted(offsets_ptr, offsets_ptr + num_rows + 1)) {
        throw py::value_error("matrix has invalid row offsets");
    }

    const int64_t count = offsets_ptr[num_rows];
    bool valid_cols, valid_costs, solved = false;
    {
        py::gil_scoped_release release;
        valid_cols = std::all_of(cols_ptr, cols_ptr + count, [&](int32_t col) { return col >= 0 && col < num_cols; });
        valid_costs = !assignite::contains_invalid(costs_ptr, count, false);
        if (valid_cols && valid_costs) {
            assignite::SparseLapSolver solver(offsets_ptr, cols_ptr, costs_ptr, num_rows, num_cols);
            solved = solver.solve();
            if (solved) std::copy_n(solver.column_of_row().begin(), num_rows, col_ptr);
        }
    }
    if (!valid_cols) throw py::value_error("matrix has invalid column indices");
    if (!valid_costs) throw py::value_error("matrix contains invalid numeric entries");
    if (!solved) throw py::value_error("no full matching exists");
    return col_ind;
}

}  // namespace

PYBIND11_MODULE(_lap_cpp, m, py::mod_gil_not_used())
{
    m.def("linear_sum_assignment", &linear_sum_assignment, py::arg("cost_matrix"), py::arg("maximize") = false);

    // noconvert() makes a wrong dtype or layout an error instead of a silent copy, which would
    // lose the updated prices.
    m.def("linear_sum_assignment_warm", &linear_sum_assignment_warm, py::arg("cost").noconvert(), py::arg("maximize"),
          py::arg("prices").noconvert(), py::arg("previous").noconvert());

    m.def("solve_sparse", &solve_sparse, py::arg("offsets"), py::arg("cols"), py::arg("costs"), py::arg("num_rows"),
          py::arg("num_cols"));
}
