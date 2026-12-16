"""Assignment problem solvers."""

from ._assignment import linear_sum_assignment
from ._qap import quadratic_assignment

__all__ = ["linear_sum_assignment", "quadratic_assignment"]
