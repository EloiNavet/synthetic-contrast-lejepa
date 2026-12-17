"""SIGReg — the LeJEPA sketched isotropic-Gaussian regularizer.

Moved out of ``scanner.py``: the statistic has nothing to do with scanner metadata, it is
one of the three interchangeable distribution regularizers selected by
``ssl.regularizer.kind``. ``scanner.sigreg_loss`` remains as a re-export.

Unlike the sliced-Wasserstein form used by VISReg, this compares empirical *characteristic
functions* (Epps-Pulley) rather than sorted projections, so it has no square root of a
variance and stays finite under collapse.
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.nn import functional as dist_nn


def sigreg_loss(
    embeddings: torch.Tensor | None,
    *,
    global_step: int = 0,
    num_slices: int = 256,
    num_points: int = 17,
    t_min: float = -5.0,
    t_max: float = 5.0,
) -> torch.Tensor:
    """Sketched isotropic Gaussian ECF regularizer.

    This follows the LeJEPA-style SIGReg idea: compare projected embedding empirical
    characteristic functions to a standard Gaussian characteristic function over
    random one-dimensional sketches.
    """
    if embeddings is None:
        return torch.tensor(0.0)
    if embeddings.numel() == 0:
        return embeddings.sum() * 0.0
    x = embeddings.float()
    if x.ndim != 2:
        x = x.view(x.shape[0], -1)
    distributed = dist.is_available() and dist.is_initialized()
    if x.shape[0] < 1 or x.shape[1] < 1 or (x.shape[0] < 2 and not distributed):
        return x.sum() * 0.0

    slices = max(1, int(num_slices))
    points = max(3, int(num_points))
    generator = torch.Generator(device=x.device) if x.is_cuda else torch.Generator()
    generator.manual_seed(int(global_step) + 17_129)
    directions = torch.randn(x.shape[1], slices, generator=generator, device=x.device, dtype=x.dtype)
    directions = F.normalize(directions, dim=0, eps=1e-12)
    projected = x @ directions
    t = torch.linspace(float(t_min), float(t_max), points, device=x.device, dtype=x.dtype)
    gaussian_cf = torch.exp(-0.5 * t.square())
    angles = projected.unsqueeze(-1) * t.view(1, 1, -1)
    empirical_real_sum = torch.cos(angles).sum(dim=0)
    empirical_imag_sum = torch.sin(angles).sum(dim=0)
    n = x.new_tensor(float(x.shape[0]))
    if distributed:
        # The Epps-Pulley statistic is nonlinear: aggregate the empirical
        # characteristic function before squaring, with autograd across ranks.
        empirical_real_sum = dist_nn.all_reduce(empirical_real_sum, op=dist.ReduceOp.SUM)
        empirical_imag_sum = dist_nn.all_reduce(empirical_imag_sum, op=dist.ReduceOp.SUM)
        n = dist_nn.all_reduce(n, op=dist.ReduceOp.SUM)
    empirical_real = empirical_real_sum / n.clamp_min(1.0)
    empirical_imag = empirical_imag_sum / n.clamp_min(1.0)
    squared_error = (empirical_real - gaussian_cf).square() + empirical_imag.square()
    statistic = torch.trapezoid(squared_error * gaussian_cf, t, dim=1) * n.clamp_min(1.0)
    return statistic.mean()


# --------------------------------------------------------------------------------------------
# Half-domain Epps-Pulley kernel (the LeJEPA reference form)
# --------------------------------------------------------------------------------------------

QUADRATURES = ("symmetric", "half_domain")
STATISTICS = ("gathered", "local")
DIRECTIONS = ("seeded_shared", "fresh_synced")
#: The dtype used to draw and normalise the half-domain directions. "input" uses the embeddings’ dtype.
#: The LeJEPA reference draws and unit-normalises directions in float32, then casts them to the embeddings’ dtype.
DIRECTION_DTYPES = ("input", "float32")


def half_domain_quadrature(*, domain_max: float = 3.0, knots: int = 17, dtype=torch.float32, device=None):
    """Knots ``t_i = i * h`` on ``[0, domain_max]`` and the symmetry-doubled trapezoid weights.

    The Epps-Pulley integrand is even in ``t``, so ``∫_{-a}^{a} = 2 ∫_{0}^{a}``: endpoints get
    ``h`` and interior knots ``2h`` (plain trapezoid ``h/2`` / ``h``, doubled), multiplied by the
    Gaussian window ``exp(-t²/2)``. This is the quadrature of the LeJEPA reference code
    (``MINIMAL.md`` / ``univariate/epps_pulley.py``) for reference comparisons.
    """
    if int(knots) < 2 or float(domain_max) <= 0.0:
        raise ValueError("half-domain quadrature needs knots >= 2 and domain_max > 0.")
    step = float(domain_max) / (int(knots) - 1)
    t = torch.arange(int(knots), dtype=dtype, device=device) * step
    trapezoid = torch.full((int(knots),), 2.0 * step, dtype=dtype, device=device)
    trapezoid[0] = step
    trapezoid[-1] = step
    return t, trapezoid * torch.exp(-0.5 * t.square())


def sigreg_half_domain_loss(
    views: torch.Tensor,
    *,
    num_slices: int = 256,
    domain_max: float = 3.0,
    knots: int = 17,
    statistic: str = "local",
    directions: str = "fresh_synced",
    global_step: int = 0,
    direction_dtype: str = "input",
) -> torch.Tensor:
    """Epps-Pulley SIGReg on ``[views, batch, dim]`` with the half-domain quadrature.

    * ``directions="fresh_synced"``: ``num_slices`` directions drawn from the *global* torch RNG
      on every call, unit-normalised, averaged across DDP ranks and re-normalised so every rank
      tests the same basis (released-recipe semantics). ``"seeded_shared"``: drawn from a
      generator seeded by ``global_step`` (identical on every rank without a collective).
    * ``statistic="local"``: the empirical characteristic function is the rank-local batch and
      the statistic is scaled by the local ``batch`` (released-recipe semantics: DDP then
      averages one objective per rank). ``"gathered"``: the ECF is all-reduced across ranks with
      autograd and scaled by the global sample count (LeJEPA-library semantics).
    * ``direction_dtype`` (:data:`DIRECTION_DTYPES`): the dtype ``A`` is drawn and normalised in. On a float32 input
      both modes draw the same basis; on a bf16 input ``"input"`` normalises in bf16, ``"float32"`` normalises in
      float32 and then rounds, as the official library does under autocast.
    * The projection ``views @ A`` runs in the input dtype (bf16 under autocast); everything
      after it -- cos/sin, means, quadrature -- runs in float32.

    The three-axis mean over ``[views, batch, ...]`` follows the reference: ECF mean over the
    batch axis, then an unweighted mean over views and directions.
    """
    if views.ndim != 3:
        raise ValueError(f"sigreg_half_domain_loss expects [views, batch, dim], got {tuple(views.shape)}.")
    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be one of {STATISTICS}, got {statistic!r}.")
    if directions not in DIRECTIONS:
        raise ValueError(f"directions must be one of {DIRECTIONS}, got {directions!r}.")
    if direction_dtype not in DIRECTION_DTYPES:
        raise ValueError(f"direction_dtype must be one of {DIRECTION_DTYPES}, got {direction_dtype!r}.")
    num_views, batch, dim = views.shape
    if num_views < 1 or batch < 1 or dim < 1:
        raise ValueError("SIGReg received an empty view, batch, or feature dimension.")
    slices = max(1, int(num_slices))
    distributed = dist.is_available() and dist.is_initialized()

    basis_dtype = views.dtype if direction_dtype == "input" else torch.float32
    if directions == "fresh_synced":
        basis = torch.randn(dim, slices, device=views.device, dtype=basis_dtype)
        basis = basis / basis.norm(dim=0, keepdim=True).clamp_min(1e-8)
        if distributed:
            dist.all_reduce(basis, op=dist.ReduceOp.SUM)
            basis = basis / dist.get_world_size()
            basis = basis / basis.norm(dim=0, keepdim=True).clamp_min(1e-8)
    else:
        generator = torch.Generator(device=views.device) if views.is_cuda else torch.Generator()
        generator.manual_seed(int(global_step) + 17_129)
        basis = torch.randn(dim, slices, generator=generator, device=views.device, dtype=basis_dtype)
        basis = basis / basis.norm(dim=0, keepdim=True).clamp_min(1e-8)

    # A no-op in the historical mode; in the float32 mode the rounding autocast applies to the library's basis.
    sketch = torch.matmul(views, basis.to(views.dtype)).float()  # [V, B, K]
    t, quad_weight = half_domain_quadrature(domain_max=domain_max, knots=knots, dtype=torch.float32, device=views.device)
    angles = sketch.unsqueeze(-1) * t.view(1, 1, 1, -1)  # [V, B, K, knots]
    empirical_real = angles.cos().mean(dim=1)
    empirical_imag = angles.sin().mean(dim=1)
    sample_count = float(batch)
    if statistic == "gathered" and distributed:
        world = dist.get_world_size()
        empirical_real = dist_nn.all_reduce(empirical_real, op=dist.ReduceOp.SUM) / world
        empirical_imag = dist_nn.all_reduce(empirical_imag, op=dist.ReduceOp.SUM) / world
        sample_count *= world
    target_real = torch.exp(-0.5 * t.square())
    integrand = (empirical_real - target_real) ** 2 + empirical_imag**2
    per_view_direction = sample_count * (integrand * quad_weight).sum(dim=-1)
    return per_view_direction.mean()
