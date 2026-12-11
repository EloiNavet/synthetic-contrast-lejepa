"""Paired initial states for synthetic-contrast arms that differ by readout, lambda or beta_vol.

One state file holds, for a fresh draw at ``seed``:

* ``model`` -- the whole backbone state (encoder; the decoder is frozen and never forwarded), identical for every arm;
* ``projector[readout]`` -- the LeJEPA projector p for each readout. ``last`` is the projector built after the
  backbone under ``torch.manual_seed(seed)``. ``multiscale`` copies every tensor of ``last`` outside the first layer
  (both BatchNorms, the 1024 -> 1024 and 1024 -> 32 layers) and draws its first layer (1120 -> 1024, weight and bias)
  afresh,
  with PyTorch's default ``nn.Linear`` initialization for that fan-in (weight: Kaiming-uniform with a = sqrt(5),
  i.e. U(-1/sqrt(fan_in), 1/sqrt(fan_in)); bias: U(-1/sqrt(fan_in), 1/sqrt(fan_in))) from a generator seeded
  ``seed + 1``;
* ``head[readout]`` -- the morphometric head q: ``last`` as built after p; ``multiscale`` drawn with the same
  default initialization from a generator seeded ``seed + 2``.

Two arms with the same readout therefore start bit-identical; two readouts share the encoder and every projector
tensor of common shape. A ``train_mean`` head (:func:`train_mean_head`) replaces q's initialization for the arms
that supervise it: bias = the mean training target, weights small and non-zero; :func:`head_learning_rate` gives
its base rate from the same calibration document.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

SCHEMA = "synthetic-an-initial-state-v1"


def _linear_default_(linear: nn.Linear, generator: torch.Generator) -> None:
    with torch.no_grad():
        nn.init.kaiming_uniform_(linear.weight, a=math.sqrt(5), generator=generator)
        bound = 1.0 / math.sqrt(linear.in_features)
        linear.bias.uniform_(-bound, bound, generator=generator)


def _first_linear(projector: nn.Module) -> tuple[str, nn.Linear]:
    for name, child in projector.named_modules():
        if isinstance(child, nn.Linear):
            return name, child
    raise ValueError("the projector has no Linear layer")


def _cpu_state(module: nn.Module) -> dict:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _summary(state: dict) -> dict:
    return {
        key: {"shape": list(value.shape), "mean": float(value.float().mean()), "std": float(value.float().std())}
        for key, value in state.items()
        if value.is_floating_point() and value.numel() > 1
    }


def make_initial_state(module_last, module_multiscale, *, seed: int) -> dict:
    """The paired state from two freshly built modules (readouts ``last`` and ``multiscale``)."""
    if module_last.readout != "last" or module_multiscale.readout != "multiscale":
        raise ValueError("make_initial_state takes a 'last' module then a 'multiscale' module")
    state = {"schema": SCHEMA, "seed": int(seed), "model": _cpu_state(module_last._online_model)}
    projector_last = _cpu_state(module_last.lejepa.projector)
    projector_multi = _cpu_state(module_multiscale.lejepa.projector)
    first_name, _ = _first_linear(module_multiscale.lejepa.projector)
    copied, drawn = [], []
    first_layer = {f"{first_name}.weight", f"{first_name}.bias"}
    for key in projector_multi:
        if key in first_layer:
            continue
        if key in projector_last and projector_last[key].shape == projector_multi[key].shape:
            projector_multi[key] = projector_last[key].clone()
            copied.append(key)
    fresh = nn.Linear(*reversed(module_multiscale.lejepa.projector.state_dict()[f"{first_name}.weight"].shape))
    _linear_default_(fresh, torch.Generator().manual_seed(int(seed) + 1))
    for suffix in ("weight", "bias"):
        projector_multi[f"{first_name}.{suffix}"] = fresh.state_dict()[suffix].clone()
        drawn.append(f"{first_name}.{suffix}")
    head_multi = nn.Linear(module_multiscale.morphometric_head.in_features, module_multiscale.morphometric_head.out_features)
    _linear_default_(head_multi, torch.Generator().manual_seed(int(seed) + 2))
    state["projector"] = {"last": projector_last, "multiscale": projector_multi}
    state["head"] = {"last": _cpu_state(module_last.morphometric_head), "multiscale": _cpu_state(head_multi)}
    state["protocol"] = {
        "projector_multiscale_copied_from_last": sorted(copied),
        "projector_multiscale_drawn": drawn,
        "first_layer_rule": "nn.Linear default: kaiming_uniform(a=sqrt(5)) weight, U(+-1/sqrt(fan_in)) bias, seed + 1",
        "head_multiscale_rule": "nn.Linear default, seed + 2",
    }
    state["parameter_counts"] = {
        "model": sum(v.numel() for v in state["model"].values() if v.is_floating_point()),
        "encoder": sum(p.numel() for p in module_last._online_model.encoder.parameters()),
        **{
            f"projector_{r}": sum(
                v.numel() for k, v in state["projector"][r].items() if "running" not in k and "num_batches" not in k
            )
            for r in ("last", "multiscale")
        },
        **{f"head_{r}": sum(v.numel() for v in state["head"][r].values()) for r in ("last", "multiscale")},
    }
    state["statistics"] = {
        "projector": {r: _summary(state["projector"][r]) for r in ("last", "multiscale")},
        "head": {r: _summary(state["head"][r]) for r in ("last", "multiscale")},
    }
    return state


#: Offset of the generator seed that redraws a projector output layer whose width differs from the state's.
OUTPUT_LAYER_SEED_OFFSET = 3


def apply_initial_state(module, state: dict, *, redraw_projector_output: bool = False) -> dict:
    """Load the backbone, the projector and the head of ``module.readout`` from ``state``, strictly.

    With ``redraw_projector_output``, a projector whose last ``Linear`` is wider or narrower than the state's (another
    z dimension) loads every other tensor from the state, and that layer alone is drawn afresh with PyTorch's default
    ``nn.Linear`` initialization for its fan-in (Kaiming-uniform a = sqrt(5) weight, U(+-1/sqrt(fan_in)) bias) from a
    generator seeded ``state seed + 3``. Any other shape difference is refused. The redrawn keys are returned.
    """
    if state.get("schema") != SCHEMA:
        raise ValueError(f"not an initial state of schema {SCHEMA}")
    readout = module.readout
    module._online_model.load_state_dict(state["model"], strict=True)
    stored = dict(state["projector"][readout])
    redrawn: list[str] = []
    own = module.lejepa.projector.state_dict()
    mismatched = sorted(k for k in own if k in stored and own[k].shape != stored[k].shape)
    if mismatched:
        last_name = [name for name, child in module.lejepa.projector.named_modules() if isinstance(child, nn.Linear)][-1]
        allowed = {f"{last_name}.weight", f"{last_name}.bias"}
        if not redraw_projector_output or set(mismatched) - allowed:
            raise ValueError(f"projector tensors {mismatched} differ in shape from the initial state")
        layer = dict(module.lejepa.projector.named_modules())[last_name]
        fresh = nn.Linear(layer.in_features, layer.out_features)
        _linear_default_(fresh, torch.Generator().manual_seed(int(state["seed"]) + OUTPUT_LAYER_SEED_OFFSET))
        for suffix in ("weight", "bias"):
            stored[f"{last_name}.{suffix}"] = fresh.state_dict()[suffix].clone()
        redrawn = sorted(allowed)
    module.lejepa.projector.load_state_dict(stored, strict=True)
    if getattr(module, "direct_groups", False):  # q158: the stored region rows, its group rows their sums
        module.load_fine_head(state["head"][readout]["weight"], state["head"][readout]["bias"])
    else:
        module.morphometric_head.load_state_dict(state["head"][readout], strict=True)
    return {"seed": state["seed"], "readout": readout, "projector_redrawn": redrawn}


def head_learning_rate(calibration: dict, readout: str, feature_dim: int, fraction: float) -> float:
    """q's base rate, such that one optimizer step moves each output by at most about ``fraction`` x RMS(residual).

    Adam moves each coordinate by about its learning rate at most, so one step changes ``u_r = W_r h + b_r`` by at
    most ``lr (||h||_1 + 1) <= lr (sqrt(D) ||h||_2 + 1)``. With ``||h||_2`` at its RMS over the fixed validation batch
    at the initial state (``calibration["h_in_rms_norm"]``) and the pooled training residual RMS of the calibration
    document, the rate is ``fraction * RMS(residual) / (sqrt(D) * RMS(||h_in||) + 1)``.
    """
    if not 0 < fraction <= 1:
        raise ValueError("the head learning-rate fraction must lie in (0, 1]")
    bound = math.sqrt(int(feature_dim)) * float(calibration["h_in_rms_norm"][readout]) + 1.0
    return float(fraction) * float(calibration["residuals"]["pooled"]["rms"]) / bound


def train_mean_head(module, *, bias: list[float], weight_std: float, seed: int) -> None:
    """q(h) = W h + b with b = the mean training target and W ~ N(0, weight_std^2) from a generator seeded ``seed``, for
    q's region rows; a head with direct group outputs (q158) gets the same region rows and their sums as group rows."""
    head = module.morphometric_head
    n_regions = getattr(module, "n_regions", head.out_features)
    if len(bias) != n_regions or weight_std <= 0:
        raise ValueError("train_mean head needs one bias per region and a positive weight_std")
    generator = torch.Generator().manual_seed(int(seed))
    weight = torch.randn((n_regions, head.in_features), generator=generator) * float(weight_std)
    bias_tensor = torch.tensor(bias, dtype=head.bias.dtype)
    if getattr(module, "direct_groups", False):
        module.load_fine_head(weight.to(head.weight.dtype), bias_tensor)
        return
    with torch.no_grad():
        head.weight.copy_(weight)
        head.bias.copy_(bias_tensor)
