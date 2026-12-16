from dask import delayed, compute
import torch
import torch.nn as nn
from matplotlib.figure import Figure
import numpy as np
from .helpers import (
    lhs_sample_generator,
    lhs_sample_generator_sphere_inside,
    lhs_sample_generator_sphere_boundary,
    solve_with_fipy,
    exact_solution_1D,
)

from .losses import (
    loss_function,
    loss_function_sphere,
    loss_function_sphere_benchmark,
    l2_loss_sphere
)

import plotly.graph_objects as go
import plotly.colors as pc
from plotly.subplots import make_subplots


class PINN(nn.Module):
    """
    A PINN composed of four layers and
    their respective tanh activation function.

    Parameters
    ----------
        n_neurons:int
            Number of neurons
        dim:int
            The number of spatial dimensions (0<dim<4).
        hidden (nn.Sequential)
            The neural network architecture itself, which is
            composed by 4 layers and their tanh activation functions.
    """

    def __init__(self, n_neurons: int = 50, dim: int = 1):
        super(PINN, self).__init__()
        self.hidden = nn.Sequential(
            nn.Linear(dim + 1, n_neurons),
            nn.Tanh(),
            nn.Linear(n_neurons, n_neurons),
            nn.Tanh(),
            nn.Linear(n_neurons, n_neurons),
            nn.Tanh(),
            nn.Linear(n_neurons, n_neurons),
            nn.Tanh(),
            nn.Linear(n_neurons, 1)
        )

    def forward(self, *coordinates: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        """
        The core method of the PINN, which approximates u(vec(x),t),
        where vec(x) means the spatial coordinates.

        Parameters
        ----------
            *coordinates:torch.Tensor
                The spatial coordinates (0<dim<4).
            t:torch.Tensor
                The temporal coordinates.

        Returns
        -------
            u: torch.Tensor
                the approximation of u(vec(x),t).
        """

        # concatenate the inputs
        inputs = torch.cat(coordinates + (t,), dim=1)
        pinn = self.hidden(inputs)
        return pinn

# pinn.py


def training_loop(n_epochs: int, n_neurons: int,
                  n_points: int, dim: int, mode: str,
                  value_x0: float, value_x1: float,
                  value_y0: float, value_y1: float, value_z0: float,
                  value_z1: float,
                  value_t0: float) -> tuple[nn.Module, list]:
    """
    Runs n_epochs loops to train a PINN by evaluating the loss
    using loss_function or loss_function_sphere if mode=='sphere'.

    Parameters
    ----------
        n_epochs:int
            The number of epochs for the training loop.
        n_neurons:int
            The numer of neurons per layer.
        n_points:int
            The number of points for LHS.
        dim:int
            The number of spatial dimensions.
        mode: str
            The type of boundary conditions.
        value_x0: float
            The dirichlet condition for x=0
        value_x1: float
            The dirichlet condition for x=1
        value_y0: float
            The dirichlet condition for y=0
        value_y1: float
            The dirichlet condition for y=1
        value_z0: float
            The dirichlet condition for z=0
        value_z1: float
            The dirichlet condition for z=1
        value_t0: float
            The initial condition.

    Returns
    -------
        model:nn.Module
            The trained PINN.
        loss_list:list
            A list containing the loss every 10 epochs.

    Raises
    ------
        ValueError
            If any of the following conditions occur:
            - dim is not 1, 2 or 3
            - mode is not "neumann", "dirichlet", "exact" or "sphere"
            - dim is different than 1 for mode "exact"
            - dim is 1 for mode "sphere"
    """

    if mode == 'sphere' and dim == 1:
        raise ValueError('Mode sphere only works with dim!=1')
    if mode == 'exact' and dim != 1:
        raise ValueError('Mode exact only works with dim==1')
    if dim <= 0 or dim >= 4:
        raise ValueError("dim must be either 1, 2 or 3")
    if (mode != "sphere" and mode != "dirichlet" and
            mode != "neumann" and mode != "exact"):
        raise ValueError("Invalid mode")

    model = PINN(n_neurons, dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # reinitialize the model parameters
    model.apply(lambda m: m.reset_parameters()
                if hasattr(m, 'reset_parameters') else None)

    # sample point generation
    if mode != 'sphere':
        all_samples = lhs_sample_generator(n_points, dim)
    else:
        all_samples = lhs_sample_generator_sphere_inside(n_points, dim)

        # generate the boundary points and make them usable
        boundary_coords = lhs_sample_generator_sphere_boundary(n_points, dim)
        boundary_coords = tuple(
            c.detach().requires_grad_(True)
            for c in lhs_sample_generator_sphere_boundary(n_points, dim)
        )

    spatial_coords = all_samples[:-1]
    t = all_samples[-1]

    loss_list = []

    for epoch in range(n_epochs):
        model.train()
        if mode != 'sphere':
            loss = loss_function(*spatial_coords, t=t, model=model, mode=mode,
                                 value_x0=value_x0, value_x1=value_x1,
                                 value_y0=value_y0, value_y1=value_y1,
                                 value_z0=value_z0, value_z1=value_z1,
                                 value_t0=value_t0)
        else:
            loss = loss_function_sphere(
                *spatial_coords, boundary_coords=boundary_coords,
                n_points=n_points,
                t=t, dim=dim, model=model, value_t0=value_t0)

        # collect loss for loss evolution
        if epoch % 10 == 0:
            loss_list.append([loss.item(), epoch])

        # backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model, loss_list


def training_loop_benchmarking(n_epochs: int, n_neurons: int,
                               n_points: int, dim: int,
                               value_t0: float) -> nn.Module:
    """
    Runs n_epochs loops to train a PINN for the radially symmetrical case.

    Parameters
    ----------
        n_epochs:int
            The number of epochs for the training loop.
        n_neurons:int
            The numer of neurons per layer.
        n_points:int
            The number of points for LHS sampling.
        dim:int
            The number of spatial dimensions.
        value_t0: float
            The initial condition

    Returns
    -------
        model:nn.Module
            The trained PINN.

    Raises
    ------
        ValueError
            If dim is not 2 or 3.
    """
    if dim <= 1 or dim >= 4:
        raise ValueError("dim must be either 2 or 3")

    model = PINN(n_neurons, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # reinitialize the model parameters
    model.apply(lambda m: m.reset_parameters()
                if hasattr(m, 'reset_parameters') else None)

    # sample point generation
    r, t = lhs_sample_generator(n_points, 1)

    for epoch in range(n_epochs):
        model.train()
        loss = loss_function_sphere_benchmark(
            r, t=t, model=model, value_t0=value_t0, d=dim)

        # backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model

# pinn.py


def generate_plot(n_epochs: int, n_neurons: int,
                  n_points: int, dim: int, mode: str, value_x0,
                  value_x1, value_y0, value_y1,
                  value_z0, value_z1, value_t0) -> tuple[Figure, str]:
    """
    Trains a PINN and then generates a plot
    of the loss evolution related to the epochs,
    a voxel plot of the solution obtained by the PINN
    compared with a voxel plot of the fipy solution if dim>1 and mode!=sphere,
    if mode=exact it generates two contour plots, one with the exact
    solution. In both cases, it also
    returns the l2 loss in respect to
    the expected solution, be it fipy or exact.
    For the sphere, the comparison is shown in different times
    with another PINN, trained on the simpified equation for radial
    simmetry, and the l2 loss is computed in respect to that, too.
    It is also calculated
    the maximum difference between those two.

    Parameters
    ----------
        n_epochs:int
            The number of epochs for the loop
        n_neurons:int
            The numer of neurons per layer.
        n_points:int
            The number of points for LHS sampling.
        dim:int
            The number of spatial dimensions.
        mode: str
            The type of boundary conditions applied.
        value_x0: float
            The dirichlet condition for x=0
        value_x1: float
            The dirichlet condition for x=1
        value_y0: float
            The dirichlet condition for y=0
        value_y1: float
            The dirichlet condition for y=1
        value_z0: float
            The dirichlet condition for z=0
        value_z1: float
            The dirichlet condition for z=1
        value_t0: float
            The initial condition.

    Returns
    -------
        fig:Figure
            A figure with the aformentioned plots depending on the mode.
        l2_loss:str
            Returns a string indicationg the l2_loss
            (and maximum difference if mode=sphere).

    Raises
    ------
        ValueError
            If any of the following conditions occur:
            - dim is not 1, 2 or 3
            - mode is not "neumann", "dirichlet", "exact" or "sphere"
            - dim is different than 1 for mode "exact"
            - dim is 1 for mode "sphere"
    """

    # make the parameters float to avoid errors with gradio
    # gradio sliders initialize values with type hint float to 0
    # which is int (same thing with  1)
    value_x0 = float(value_x0)
    value_x1 = float(value_x1)
    value_y0 = float(value_y0)
    value_y1 = float(value_y1)
    value_z0 = float(value_z0)
    value_z1 = float(value_z1)
    value_t0 = float(value_t0)

    if mode == 'sphere' and dim == 1:
        raise ValueError('Mode sphere only works with dim!=1')
    if mode == 'exact' and dim != 1:
        raise ValueError('Mode exact only works with dim==1')
    if dim <= 0 or dim >= 4:
        raise ValueError("dim must be either 1, 2 or 3")
    if (mode != "sphere" and mode != "dirichlet" and
            mode != "neumann" and mode != "exact"):
        raise ValueError("Invalid mode")

    # initialize the mode-depending parameters
    u_exact_tensor = None
    z_test = None
    benchmarking_model = None

    # collect the two solutions
    if mode != 'sphere':
        model, loss_list = training_loop(
            n_epochs, n_neurons, n_points, dim, mode, value_x0,
            value_x1, value_y0, value_y1,
            value_z0, value_z1, value_t0)
        if mode != 'exact':
            u_exact_tensor = solve_with_fipy(dim, mode, value_x0,
                                             value_x1, value_y0, value_y1,
                                             value_z0, value_z1, value_t0)

    else:
        t_l_d = delayed(training_loop)(
            n_epochs, n_neurons, n_points, dim, mode, value_x0,
            value_x1, value_y0, value_y1,
            value_z0, value_z1, value_t0)
        t_l_bench_d = delayed(training_loop_benchmarking)(
            n_epochs, n_neurons, n_points, dim, value_t0)
        (model, loss_list), benchmarking_model = compute(
            t_l_d, t_l_bench_d)

    # set the boundaries
    low, high = (-0.95, 0.95) if mode == 'sphere' else (0.025, 0.975)
    # initializing the testing points
    spatial_axis = torch.linspace(low, high, 20)
    t_test = torch.linspace(0.025, 0.975, 20)

    axes = [spatial_axis] * dim + [t_test]
    grids = torch.meshgrid(*axes, indexing='ij')
    flat_grids = [g.reshape(-1, 1) for g in grids]

    match dim:
        case 1:
            x_test, t_test = flat_grids

            model.eval()

            with torch.no_grad():
                u_pred_tensor = model(x_test, t=t_test)
                if mode == 'exact':
                    u_exact_tensor = exact_solution_1D(x_test, t_test)

            fig, l2_loss_text = plot_1d(mode, loss_list,
                                        x_test, t_test, u_pred_tensor,
                                        u_exact_tensor)

        case 2:
            x_test, y_test, t_test = flat_grids

            model.eval()

            with torch.no_grad():
                u_pred_tensor = model(x_test, y_test, t=t_test)

            fig, l2_loss_text = (
                plot_2_or_3d(mode, dim, x_test, y_test, t_test,
                             model,
                             u_pred_tensor, loss_list, n_points,
                             u_exact_tensor=u_exact_tensor,
                             benchmarking_model=benchmarking_model)
            )

        case 3:
            test_axes = [spatial_axis] * dim
            test_grids = torch.meshgrid(*test_axes, indexing='ij')
            flat_test_grids = [g.reshape(-1, 1) for g in test_grids]

            x_test, y_test, z_test = flat_test_grids

            x_loss, y_loss, z_loss, t_loss = flat_grids

            model.eval()

            with torch.no_grad():
                u_pred_tensor = model(x_loss, y_loss, z_loss, t=t_loss)

            fig, l2_loss_text = (
                plot_2_or_3d(mode, dim, x_test, y_test, t_test,
                             model,
                             u_pred_tensor, loss_list, n_points,
                             u_exact_tensor=u_exact_tensor,
                             z_test=z_test,
                             benchmarking_model=benchmarking_model)
            )

    return fig, l2_loss_text


def plot_2_or_3d(mode: str, dim: int, x_test: torch.Tensor,
                 y_test: torch.Tensor,
                 t_test: torch.Tensor, model: nn.Module,
                 u_pred_tensor: torch.Tensor,
                 loss_list: list, n_points: int,
                 u_exact_tensor: torch.Tensor = None,
                 z_test: torch.Tensor = None,
                 benchmarking_model: nn.Module = None):
    """
    Generates the plots for the 2D and 3D case.
    Namely, it generates the voxel
    plots of the model's solution and the fipy one, as well as an
    epochs-loss plot. It also calculates the L2 loss.
    In the case of the spherical problem, it also generates a
    radial plot of the solution.

    Parameters
    ----------
        mode: str
            The type of boundary conditions applied.
        dim: int,
            The number of spatial dimensions.
        x_test: torch.Tensor
            The testing points' x coordinates.
        y_test: torch.Tensor
            The testing points' y coordinates.
        t_test: torch.Tensor
            The testing times.
        model: nn.Module
            The trained PINN.
        u_pred_tensor: torch.Tensor
            The predicted solution.
        loss_list: list
            A list containing the evolution of the loss with the epochs.
        n_points: int
            The number of points to be tested.
        u_exact_tensor: torch.Tensor = None
            The fipy solution, depending on the mode.
        z_test: torch.Tensor = None
            The testing points' z coordinates.
        benchmarking_model: nn.Module = None
            The model with one dimension less for the radial benchmarking.

    Returns
    -------
        fig:Figure
            A figure with the aformentioned plots.
        l2_loss:str
            Returns a string indicationg the l2_loss.
    """
    u_pred = u_pred_tensor.numpy().flatten(
    ) if dim == 2 else u_pred_tensor.numpy().flatten()[9::20]

    u_exact = None
    if u_exact_tensor is not None:
        u_exact = (
            u_exact_tensor.numpy().flatten(
            ) if dim == 2 else u_exact_tensor.numpy().flatten()[9::20])

    x = x_test.numpy().flatten()
    y = y_test.numpy().flatten()
    z = (z_test.numpy().flatten() if dim ==
         3 else t_test.numpy().flatten())

    vmin = min(
        u_pred.min(),
        u_exact.min()) if u_exact is not None else min(
        u_pred.min(),
        u_pred.max())
    vmax = max(
        u_pred.max(),
        u_exact.max()) if u_exact is not None else max(
        u_pred.min(),
        u_pred.max())
    if vmax - vmin < 1e-6:
        vmin, vmax = vmin - 0.05, vmax + 0.05

    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{'type': 'scene'},
                {'type': 'xy'} if mode == 'sphere' else {'type': 'scene'}],
               [{'type': 'xy'}, {'type': 'xy'}]],
        subplot_titles=('Prediction (PINN)',
                        'Cartesian/Radial' if mode == 'sphere' else 'FiPy',
                        'Loss'))
    fig.update_layout(autosize=True, height=1000)

    if mode != 'sphere':
        fig.add_trace(go.Volume(
            x=x,
            y=y,
            z=z,
            value=u_pred,
            isomin=vmin,
            isomax=vmax,
            opacity=0.1,  # needs to be small to see through all surfaces
            surface_count=21,  # large number for good volume rendering
            coloraxis='coloraxis',
        ), row=1, col=1)

        fig.add_trace(go.Volume(
            x=x,
            y=y,
            z=z,
            value=u_exact,
            isomin=vmin,
            isomax=vmax,
            opacity=0.1,  # needs to be small to see through all surfaces
            surface_count=21,  # large number for good volume rendering
            coloraxis='coloraxis',
        ), row=1, col=2)
    else:
        r2 = x**2 + y**2 + (z**2 if dim == 3 else 0.0)
        inside = r2 <= 1.0
        vmin, vmax = u_pred[inside].min(), u_pred[inside].max()
        u_masked = np.where(inside, u_pred, vmin - (vmax - vmin))

        fig.add_trace(go.Volume(
            x=x,
            y=y,
            z=z,
            value=u_masked,
            isomin=vmin,
            isomax=vmax,
            opacity=0.1,  # needs to be small to see through all surfaces
            surface_count=21,  # large number for good volume rendering
            coloraxis='coloraxis',
        ), row=1, col=1)

        r_bench = torch.linspace(0, 1, 20).view(-1, 1)
        t_values = (0.0, 0.25, 0.5, 0.75, 1.0)
        colors = pc.qualitative.Plotly

        for i, t_val in enumerate(t_values):
            with torch.no_grad():
                t_fixed = torch.full_like(r_bench, t_val)
                u_radial = benchmarking_model(
                    r_bench, t=t_fixed).numpy().flatten()
                if dim == 2:
                    u_cart = model(r_bench, torch.zeros_like(r_bench),
                                   t=t_fixed).numpy().flatten()
                else:
                    u_cart = model(r_bench, torch.zeros_like(r_bench),
                                   torch.zeros_like(r_bench),
                                   t=t_fixed).numpy().flatten()

            c = colors[i % len(colors)]

            fig.add_trace(go.Scatter(
                x=r_bench.numpy().flatten(), y=u_radial, mode='lines',
                line=dict(color=c),
                name=f'radial, t={t_val}',
                legendgroup=f't{t_val}',
                legend='legend2'), row=1, col=2)

            fig.add_trace(go.Scatter(
                x=r_bench.numpy().flatten(), y=u_cart, mode='markers',
                marker=dict(color=c, symbol='x', size=7),
                name=f'cartesian, t={t_val}',
                legendgroup=f't{t_val}',
                legend='legend2'), row=1, col=2)

        fig.update_xaxes(title_text='r', row=1, col=2)
        fig.update_yaxes(title_text='u', row=1, col=2)

        fig.update_layout(
            height=1000,
            legend2=dict(
                x=1.0, y=1.0,
                xanchor='left', yanchor='top',
                orientation='v',
                bgcolor='rgba(255,255,255,0.6)',
            ),
        )

    losses = [item[0] for item in loss_list]
    epochs = [item[1] for item in loss_list]

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=losses,
            mode='lines',
            name='loss',
            showlegend=False),
        row=2,
        col=1)

    fig.update_yaxes(type='log', title_text='loss', row=2, col=1)
    fig.update_xaxes(title_text='epoch', row=2, col=1)

    fig.update_layout(
        coloraxis=dict(
            cmin=vmin, cmax=vmax, colorscale='Viridis',
            colorbar=dict(
                orientation='v', thickness=15,
                len=0.44, lenmode='fraction',
                x=-0.2, xanchor='left',
                y=1.0, yanchor='top',
            ),
        ),
    )

    if mode == "sphere":
        l2_loss_text = l2_loss_sphere(n_points, model, benchmarking_model, dim)
    else:
        l2_loss_not_sphere = nn.functional.mse_loss(u_exact_tensor,
                                                    u_pred_tensor)
        l2_loss_text = f'L2 loss={l2_loss_not_sphere}'

    return fig, l2_loss_text


def plot_1d(mode: str, loss_list: list, x_test: np.ndarray,
            t_test: np.ndarray, u_pred_tensor: torch.Tensor,
            u_exact_tensor: torch.Tensor) -> tuple[Figure, str]:
    """
    Generates the plots for the 1D case. Namely, it generates the contour
    plots of the model's solution and the fipy/exact one, as well as an
    epochs-loss plot. It also calculates the L2 loss.

    Parameters
    ----------
        mode: str
            The type of boundary conditions applied.
        loss_list: list
            A list containing the evolution of the loss with the epochs.
        x_test: np.ndarray
            The testing points.
        t_test: np.ndarray
            The testing times.
        u_pred_tensor: torch.Tensor
            The predicted solution.
        u_exact_tensor: torch.Tensor = None
            The exact solution or the fipy solution depending on the mode.

    Returns
    -------
        fig:Figure
            A figure with the aformentioned plots.
        l2_loss:str
            Returns a string indicationg the l2_loss.
    """

    losses = [item[0] for item in loss_list]
    epochs = [item[1] for item in loss_list]

    low, high = (-0.95, 0.95)
    spatial_axis = np.linspace(low, high, 20)
    t_test = np.linspace(0.025, 0.975, 20)

    u_pred = u_pred_tensor.numpy().reshape(20, 20)
    u_exact = u_exact_tensor.numpy(). reshape(20, 20)

    vmin = min(
        u_pred.min(),
        u_exact.min())
    vmax = max(
        u_pred.max(),
        u_exact.max())
    if vmax - vmin < 1e-6:
        vmin, vmax = vmin - 0.05, vmax + 0.05

    prediction = 'exact' if mode == 'exact' else 'fipy'

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=('Prediction (PINN)',
                                        prediction,
                                        'loss'))
    fig.update_layout(autosize=True, height=1000)

    n_levels = 20
    contours = dict(start=vmin, end=vmax, size=(vmax - vmin) / n_levels)

    fig.add_trace(go.Contour(x=spatial_axis, y=t_test, z=u_pred,
                             coloraxis='coloraxis', contours=contours), 1, 1)
    fig.add_trace(go.Contour(x=spatial_axis, y=t_test, z=u_exact,
                             coloraxis='coloraxis', contours=contours), 1, 2)

    fig.update_layout(
        coloraxis=dict(cmin=vmin, cmax=vmax, colorscale='Viridis',
                       colorbar=dict(len=0.44, y=0.78, thickness=15)),
    )
    fig.update_xaxes(title_text='x', row=1, col=1)
    fig.update_xaxes(title_text='x', row=1, col=2)
    fig.update_yaxes(title_text='t', row=1, col=1)
    fig.update_yaxes(title_text='t', row=1, col=2)

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=losses,
            mode='lines',
            name='loss',
            showlegend=False),
        row=2,
        col=1)

    fig.update_yaxes(type='log', title_text='loss', row=2, col=1)
    fig.update_xaxes(title_text='epoch', row=2, col=1)

    l2_loss = nn.functional.mse_loss(u_exact_tensor, u_pred_tensor)
    l2_loss_text = f'L2 loss={l2_loss}'
    return fig, l2_loss_text
