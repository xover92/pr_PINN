import torch
import math
import pytest
import itertools
from pr_PINN.helpers import (
    lhs_sample_generator,
    lhs_sample_generator_sphere_boundary,
    lhs_sample_generator_sphere_inside,
    exact_solution_1D,
)

# solve with fipy: not tested (depends on native funcs)
# exact_solution_1d: tested
# lhs_sample_generator: shape checking
# lhs for in sphere: shape and svalue check
# lhs for boundary sphere: shape and value check

x_vals = [0.0, 1.0, 0.5]
t_vals = [0.0, 1.0, 0.5]

test_cases_exact_sol = [(x, t, (1+math.exp((0.06**-0.5)*x-5*t/6))**-2)
                        for x, t in itertools.product(x_vals, t_vals)]


@pytest.mark.parametrize("x_val, t_val, expected", test_cases_exact_sol)
def test_exact_solution_1d(x_val, t_val, expected):
    """
    Given a point x, t in the interval [0.0, 1.0]^2,

    When the exact solution in 1D for the kpp-Fisher equation
    is computed in that point,

    Then the result should be close to the expected one given by
    (1+e^((0.06^-0.5)*x-5*t/6))^-2.
    """
    x = torch.tensor([[x_val]], requires_grad=True)
    t = torch.tensor([[t_val]], requires_grad=True)

    result = exact_solution_1D(x, t)
    assert torch.allclose(result, torch.tensor([[expected]]))  # nosec B101


def test_lhs_sample_shape_and_properties():
    """
    Given the number of spatial dimensions and the number of points
    to be generated,

    When they are generated with lhs,

    Then the generated points should be of one dimension more than
    the spatial ones, and they should be the asked number, and all
    with requires_grad=True and with values in [0.0, 1.0] for every coordinate
    """
    for dim in [1, 2, 3]:
        points = lhs_sample_generator(100, dim)
        assert len(points) == dim+1  # nosec B101
        for point in points:
            assert point.shape == (100, 1)  # nosec B101
            assert point.requires_grad is True  # nosec B101
            assert torch.all(point <= 1) and torch.all(
                point >= 0)  # nosec B101


def test_lhs_sphere_shape_and_properties():
    """
    Given the number of spatial dimensions and the number of points
    to be generated,

    When they are generated with lhs for a sphere boundary,

    Then the generated points should be of the same dimension as
    the spatial ones, and they should be the asked number, and all
    with requires_grad=True and with values in [-1.0, 1.0] for every
    coordinate, and they should all have radius close to 1.
    """
    for dim in [2, 3]:
        points = lhs_sample_generator_sphere_boundary(100, dim)
        assert len(points) == dim  # nosec B101
        radius = 0
        for point in points:
            assert point.shape == (100, 1)  # nosec B101
            assert point.requires_grad is True  # nosec B101
            assert torch.all(point <= 1) and torch.all(
                point >= -1)  # nosec B101
            radius += point**2
        assert torch.allclose(radius, torch.ones_like(radius))  # nosec B101


def test_lhs__in_sphere_shape_and_properties():
    """
    Given the number of spatial dimensions and the number of points
    to be generated,

    When they are generated with lhs for the inside of a sphere,

    Then the generated points should be of one dimension more than
    the spatial ones, and they should be the asked number, and all
    with requires_grad=True and with values in [-1.0, 1.0] for every
    coordinate and time should also be positive,
    and they should all have radius in [0.0, 1.0].
    """
    for dim in [2, 3]:
        points = lhs_sample_generator_sphere_inside(100, dim)
        assert len(points) == dim+1  # nosec B101
        radius = 0
        for point in points:
            assert point.shape == (100, 1)  # nosec B101
            assert point.requires_grad is True  # nosec B101
            assert torch.all(point <= 1) and torch.all(
                point >= -1)  # nosec B101
        for point in points[:-1]:
            radius += point**2

        assert torch.all(points[-1] >= 0.0)  # nosec B101
        assert torch.all(radius <= 1.0)  # nosec B101
        assert torch.all(radius >= 0.0)  # nosec B101
