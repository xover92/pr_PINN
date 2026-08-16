import math
from pr_PINN.pinn import (
    generate_plot
)

# training_loop: tested by dependencies
# training benchmark: tested dependencies
# generate_plot: tested dependencies, done branching test
#  (also done sphere part)


def test_generate_plot_dirichlett_neumann():
    """
    Given the number of spatial dimensions and the mode (between "dirichlet"
    and "neumann"),

    When generating the plot with those parameters as dim and mode
    and arbitrary ones for the rest,

    Then the value of the loss should not be NaN and it should also be
    positive, by definition.
    """
    for dim in [1, 2, 3]:
        for mode in ['dirichlet', 'neumann']:
            fig, l2_loss_text = generate_plot(
                2, 2, 25, dim, mode, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)
            loss_value = float(l2_loss_text.split('=')[1])
            assert not math.isnan(loss_value)  # nosec B101
            assert loss_value >= 0  # nosec B101


def test_generate_plot_exact():
    """
    Given the mode as exact,

    When generating the plot with dim=1 in exact mode
    and arbitrary ones for the rest of the parameters,

    Then the value of the loss should not be NaN and it should also be
    positive, by definition.
    """
    fig, l2_loss_text = generate_plot(
        2, 2, 25, 1, 'exact', 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)
    loss_value = float(l2_loss_text.split('=')[1])
    assert not math.isnan(loss_value)  # nosec B101
    assert loss_value >= 0  # nosec B101


def test_generate_plot_sphere():
    """
    Given the number of spatial dimensions,

    When generating the plot with those as dim and mode="sphere"
    and arbitrary ones for the rest of the parameters,

    Then the value of the loss should not be NaN and it should also be
    positive, by definition, and the same should be true for the L2 loss.
    """
    for dim in [2, 3]:
        fig, l2_loss_text = generate_plot(
            2, 2, 25, dim, 'sphere', 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)
        l2_value = float((l2_loss_text.split('=')[1]).split(',')[0])
        max_difference = float(l2_loss_text.split('=')[2])
        assert not math.isnan(l2_value)  # nosec B101
        assert l2_value >= 0  # nosec B101
        assert not math.isnan(max_difference)  # nosec B101
        assert max_difference >= 0  # nosec B101
