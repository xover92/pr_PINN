import torch
import torch.nn as nn
from .helpers import (
    lhs_sample_generator_sphere_boundary,
    lhs_sample_generator_sphere_inside,
    exact_solution_1D,
)


def pde_residual(*coordinates: torch.Tensor,
                 t: torch.Tensor, model: nn.Module,
                 D: float = 0.01, R: float = 1) -> torch.Tensor:
    """
    Calculates the residual of the KPP-Fisher equation
    (du_dt-D*(laplacian)-R*u*(1-u)) for a model in input
    in the points given by the coordinates and t.

    Parameters
    ----------
        *coordinates:torch.Tensor
            The spatial coordinates (0<dim<4).
        model: nn.Module
            The model which will be evaluated
        t:torch.Tensor
            The temporal coordinates.
        D:float=0.01
            The diffusion coefficient.
        R:float=1
            The reaction rate.

    Returns
    -------
        residual:torch.Tensor
            The residual of the KPP-Fisher equation
            (du_dt-D*(laplacian)-R*u*(1-u)) in all the points
            described by the coordinates and t.
    """

    u = model(*coordinates, t=t)

    # temporal derivative
    du_dt = torch.autograd.grad(u, t, torch.ones_like(
        u), create_graph=True)[0]

    # compute the laplacian
    laplacian = 0
    for coord in coordinates:
        # first derivative
        du_dcoord = torch.autograd.grad(
            u, coord, create_graph=True, grad_outputs=torch.ones_like(u))[0]
        # second derivative
        d2u_dcoord2 = torch.autograd.grad(
            du_dcoord, coord, create_graph=True,
            grad_outputs=torch.ones_like(du_dcoord))[0]

        laplacian += d2u_dcoord2

    # kpp-fisher residual
    residual = du_dt-D*(laplacian)-R*u*(1-u)
    return residual


def pde_residual_benchmark(r: torch.Tensor,
                           t: torch.Tensor, model: nn.Module,  d: int,
                           D: float = 0.01, R: float = 1) -> torch.Tensor:
    """
    Calculates the residual of the KPP-Fisher equation, simplified for
    radially symmetrical conditions, namely
    du_dt-D*(d2u_dr2+((d-1)/r)*du_dr)-R*u*(1-u),
    where d=2 for the 2d and 3 for 3d, for the input model.

    Parameters
    ----------
        r:torch.Tensor
            The radial coordinates.
        t:torch.Tensor
            The temporal coordinates.
        model: nn.Module
            The model which will be evaluated
        D:float=0.01
            The diffusion coefficient.
        d: int
            The d coefficient for the equation. d=2 for the 2d and 3 for 3d.
        R:float=1
            The reaction rate.

    Returns
    -------
        residual:torch.Tensor
            The residual of the simplified KPP-Fisher equation for the input
            model.
    """

    u = model(r, t=t)

    # temporal derivative
    du_dt = torch.autograd.grad(u, t, torch.ones_like(
        u), create_graph=True)[0]

    # first derivative
    du_dr = torch.autograd.grad(
        u, r, create_graph=True, grad_outputs=torch.ones_like(u))[0]
    # second derivative
    d2u_dr2 = torch.autograd.grad(
        du_dr, r, create_graph=True,
        grad_outputs=torch.ones_like(du_dr))[0]

    # kpp-fisher residual
    residual = du_dt-D*(d2u_dr2+(d-1)*torch.pow(r, -1)*du_dr)-R*u*(1-u)
    return residual


def loss_function_sphere_benchmark(r: torch.Tensor,
                                   t: torch.Tensor,
                                   model: nn.Module, d: int,
                                   value_t0: float = 0.0) -> torch.Tensor:
    """
    Calculates the loss for a model in the case of a radially symmetrical
    initial condition, as the sum of the squared values of the mean of
    u-value_t0 at t=0, du/dt at r=0, 1 and the squared pde.

    Parameters
    ----------
        r:torch.Tensor
            The radial coordinates.
        t:torch.Tensor
            The temporal coordinates.
        model: nn.Module
            The PINN.
        D:float=0.01
            The diffusion coefficient.
        value_t0: float
            The initial condition.

    Returns
    -------
        loss: torch.Tensor
            The total loss, as the sum of the one for the boundaries,
            the initial condition and the pde.
    """
    # initial condition loss
    u_pr = model(r, t=torch.zeros_like(t))
    u_ex = torch.full_like(t, value_t0)
    loss_ic = torch.mean((u_pr-u_ex)**2)

    # boundary conditions loss (neumann & regularity)
    r_0 = torch.zeros_like(r, requires_grad=True)
    r_1 = torch.ones_like(r, requires_grad=True)
    u_pr_0 = model(r_0, t=t)
    u_pr_1 = model(r_1, t=t)
    du_dr_0 = torch.autograd.grad(
        u_pr_0, r_0, create_graph=True,
        grad_outputs=torch.ones_like(u_pr))[0]
    du_dr_1 = torch.autograd.grad(
        u_pr_1, r_1, create_graph=True,
        grad_outputs=torch.ones_like(u_pr))[0]
    loss_bc = torch.mean(du_dr_0**2)+torch.mean(du_dr_1**2)

    # residual loss
    loss_pde = torch.mean(pde_residual_benchmark(r, t=t, model=model, d=d)**2)

    # total loss
    loss = loss_bc+loss_ic+loss_pde

    return loss


def neumann_condition(*coordinates: torch.Tensor,
                      t: torch.Tensor, model: nn.Module) -> torch.Tensor:
    """
    Computes the Neumann condition loss (null flux) for a
    square, rectangular or 1d [0, 1]^dim domain.

    Parameters
    ----------
        *coordinates: torch.Tensor
            The spatial coordinates.
        t: torch.Tensor
            The temporal coordinates.
        model: nn.Module
            The model for evaluation.

    Returns
    -------
        loss: torch.Tensor
            The Neumann condition loss, equal to the square mean of
            the first derivative in the input points.
    """
    loss = 0.0
    # compute the first derivative and sum it to the loss
    for i, coord in enumerate(coordinates):
        for boundary_val in (0.0, 1.0):
            boundary_coords = list(coordinates)
            boundary_coords[i] = torch.full_like(coord, boundary_val,
                                                 requires_grad=True)

            u_b = model(*boundary_coords, t=t)
            du_dcoord = torch.autograd.grad(
                u_b, boundary_coords[i], create_graph=True,
                grad_outputs=torch.ones_like(u_b))[0]
            loss += torch.mean(du_dcoord**2)
    return loss


def dirichlet_condition(*coordinates: torch.Tensor,
                        t: torch.Tensor, model: nn.Module,
                        value_x0: float = 0.0,
                        value_x1: float = 0.0,
                        value_y0: float = 0.0, value_y1: float = 0.0,
                        value_z0: float = 0.0,
                        value_z1: float = 0.0) -> torch.Tensor:
    """
    Computes the dirichlet conditions' loss for a
    square, rectangular or 1d [0, 1]^dim domain.

    Parameters
    ----------
        *coordinates: torch.Tensor
            The spatial coordinates.
        t: torch.Tensor
            The temporal coordinates.
        model: nn.Module
            The PINN.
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

    Returns
    -------
        loss: torch.Tensor
            The Dirichlet condition loss, which is the squared difference
            between the expected value (the set boundary value) and the value
            computed by the model.
    """
    loss = 0.0

    # create a matrix for the boundary conditions so that
    # u_ex_matrix[i][0]=value_i0 etc
    u_ex_matrix = [[value_x0, value_x1],
                   [value_y0, value_y1],
                   [value_z0, value_z1]]

    # compute the loss
    for i, coord in enumerate(coordinates):
        for boundary_index, boundary_val in enumerate((0.0, 1.0)):
            boundary_coords = list(coordinates)
            boundary_coords[i] = torch.full_like(coord, boundary_val,
                                                 requires_grad=True)

            u_pr = model(*boundary_coords, t=t)
            u_ex = u_ex_matrix[i][boundary_index]
            loss += torch.mean((u_pr-u_ex)**2)
    return loss


def loss_function(*coordinates: torch.Tensor, mode: str = "dirichlet",
                  t: torch.Tensor,
                  model: nn.Module, value_x0: float = 0.0,
                  value_x1: float = 0.0,
                  value_y0: float = 0.0, value_y1: float = 0.0,
                  value_z0: float = 0.0,
                  value_z1: float = 0.0,
                  value_t0: float = 0.0) -> torch.Tensor:
    """
    Computes the loss function as the sum of the initial conditions loss,
    boundary conditions loss and the residual loss for a
    square, rectangular or 1d [0, 1]^dim domain.

    Parameters
    ----------
        *coordinates:torch.Tensor
            The spatial coordinates (0<dim<4).
        mode: str = "dirichlet"
            The type of boundary conditions applied.
        t:torch.Tensor
            The temporal coordinates
        model:nn.Module
            The model to train.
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
        loss: torch.Tensor
            The loss function numerical result, which is calculated by
            using pde_residual to calculate the physics loss, mode_condition
            for the boundary condition and by calculating the initial condition
            loss inside the function, as the squared difference between the
            result obtained by the model and value_t0.

    Raises
    ------
        ValueError
            If mode is not "neumann", "dirichlet" or "exact".
    """
    # initial condition loss
    u_pr = model(*coordinates, t=torch.zeros_like(t))
    if mode == 'exact':
        u_ex = exact_solution_1D(
            coordinates[0], torch.zeros_like(coordinates[0]))
    else:
        u_ex = torch.full_like(t, value_t0)
    loss_ic = torch.mean((u_pr-u_ex)**2)

    # boundary conditions loss
    match mode:
        case 'neumann':
            loss_bc = neumann_condition(*coordinates, t=t, model=model)

        case 'exact':
            u_0_pr = model(torch.zeros_like(t), t=t)
            u_1_pr = model(torch.ones_like(t), t=t)
            u_0_ex = exact_solution_1D(torch.zeros_like(t), t=t)
            u_1_ex = exact_solution_1D(torch.ones_like(t), t=t)

            loss_bc = torch.mean((u_0_pr - u_0_ex)**2) + \
                torch.mean((u_1_ex-u_1_pr)**2)
        case 'dirichlet':
            # to avoid disagreements in the angles
            t_bc = 0.05 + (1 - 0.05) * t
            loss_bc = dirichlet_condition(*coordinates, t=t_bc,
                                          model=model, value_x0=value_x0,
                                          value_x1=value_x1,
                                          value_y0=value_y0,
                                          value_y1=value_y1,
                                          value_z0=value_z0,
                                          value_z1=value_z1)
        case _:
            raise ValueError(
                "mode must be dirichlet or neumann or exact")

    # residual loss
    loss_pde = torch.mean(pde_residual(*coordinates, t=t, model=model)**2)

    # total loss
    loss = loss_bc+loss_ic+loss_pde

    return loss


def neumann_condition_sphere(*coordinates: torch.Tensor,
                             t: torch.Tensor,
                             model: nn.Module) -> torch.Tensor:
    """
    Calculates the loss for Neumann conditions in the unit circle/sphere
    for the input model.

    Parameters
    ----------
        *coordinates: torch.Tensor
            The spatial coordinates.
        t: torch.Tensor
            The temporal coordinates.
        model: nn.Module
            The model to be trained.

    Returns
    -------
        loss: torch.Tensor
        The loss determined by Neumann conditions as the mean squared
        first derivatives.
    """
    loss = 0.0
    u_b = model(*coordinates, t=t)
    output_type = torch.ones_like(u_b)  # necessary for flake8 linetoolong

    # compute the first derivative and sum it to the loss
    neumann = sum(torch.autograd.grad(u_b, coord, create_graph=True,
                                      grad_outputs=output_type)[0]*coord
                  for coord in coordinates)
    loss += torch.mean(neumann**2)
    return loss


def loss_function_sphere(*coordinates: torch.Tensor, t: torch.Tensor,
                         n_points: int, dim: int,
                         value_t0: float, model: nn.Module) -> torch.Tensor:
    """
    Calculates the total loss for a sphere/circle, by summing the boundary loss
    the physics loss and the initial conditions loss.

    Parameters
    ----------
        *coordinates: torch.Tensor
            The spatial coordinates.
        t: torch.Tensor
            The temporal coordinates.
        n_points: int
            The number of points (used for the boundary)
        dim: int
            The number of spatial dimensions (either 2 or 3)
        value_t0: float
            The initial condition.
        model: nn.Module
            The mode to be trained.

    Returns
    -------
        total_loss: torch.Tensor
            The total loss, the sum of the boundary conditions loss calculated
            with neuman_condition_sphere, the initial condition loss and the
            physics loss calculated as the mean squared pde_residual.

    Raises
    ------
        ValueError
            If dim is not 2 or 3.
    """

    if dim <= 1 or dim >= 4:
        raise ValueError("dim must be either 2 or 3")

    # boundary loss
    boundary_coords = lhs_sample_generator_sphere_boundary(n_points, dim)
    loss_bc = neumann_condition_sphere(*boundary_coords, t=t, model=model)

    # physics loss, only inside the sphere
    loss_pde = torch.mean(pde_residual(*coordinates, t=t, model=model)**2)

    # initial condition loss
    u_pr = model(*coordinates, t=torch.zeros_like(t))
    u_ex = torch.full_like(t, value_t0)
    loss_ic = torch.mean((u_pr-u_ex)**2)

    total_loss = loss_bc+loss_pde+loss_ic
    return total_loss


def l2_loss_sphere(n_points: int, model: nn.Module,
                   benchmarking_model: nn.Module, dim: int) -> str:
    """
    Calculates the l2 loss between the PINN trained on cartesian coordinates
    and the one on the symmatrical equation for a circular/spherical domain.

    Parameters
    ----------
        n_point: int
            The number of sampling points.
        model: nn.Module
            The PINN trained on cartesian coordinates.
        benchmarking_model: nn.Module
            The Pinn trained on the simple one dimensional equation.
        dim: int
            The number of spatial dimensions.

    Returns
    -------
        l2_loss_text: str
        A string containing the l2 loss and the maximum
        difference between the models.

    Raises
    ------
        ValueError
            If dim is not 1, 2 or 3.
    """

    if dim <= 0 or dim >= 4:
        raise ValueError("dim must be either 1, 2 or 3")

    # sample some points then calculate their radius
    *coords, t = list(lhs_sample_generator_sphere_inside(n_points, dim))
    radius = torch.sqrt(sum(c**2 for c in coords)).detach()

    # compute the trained models' outputs
    with torch.no_grad():
        u_cartesian = model(*coords, t=t)
        u_radial = benchmarking_model(radius, t=t)

    # calculate the maximum difference
    diff = u_cartesian - u_radial
    max_diff = torch.max(torch.abs(diff))

    # calculate l2 loss
    l2_loss = nn.functional.mse_loss(u_cartesian, u_radial)

    l2_loss_text = f'L2 loss = {l2_loss}, maximum difference = {max_diff}'

    return l2_loss_text
