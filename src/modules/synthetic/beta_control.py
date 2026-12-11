"""Control of ``beta_vol`` during training, so that the morphometric term stays auxiliary to the LeJEPA terms.

Rule (``cap_rho_max``). Every ``every_n_steps`` optimizer steps (from step 0), on that step's training batch, at the
weights the step starts from, the encoder gradients of the three weighted terms are measured separately:

    r_k = ||grad L_vol|| / max(||grad (1 - lambda) L_pred||, ||grad lambda L_reg||)        (unweighted L_vol)
    beta_k = min(beta_max, max(beta_min, target_rho / r_k))

and ``beta_k`` weighs ``L_vol`` from that same step on, until the next measurement. At a measured step the
influence ``rho = beta_k r_k`` therefore equals ``target_rho`` (less when ``beta_max`` binds); between measurements it
drifts with ``r``. ``rho_before = beta_{k-1} r_k``, the influence the previous beta had on the new batch, is recorded
at every measured step: it is how the rule is checked between updates. There is no lower bound on the influence
(``beta_min`` only bounds beta). A measurement that is not finite (an fp16 overflow) leaves beta unchanged.

The ratio is reported against three LeJEPA references: the larger weighted term (the rule's, ``rho``), the norm of
their vector sum ``||grad[(1 - lambda) L_pred + lambda L_reg]||`` (``rho_vector_sum``) and the sum of their norms
(``rho_norm_sum``). ``rho_norm_sum <= rho <= 2 rho_norm_sum`` always holds; ``rho_vector_sum`` exceeds ``rho``
when the two LeJEPA terms are anti-aligned enough for their sum to be shorter than the larger of them.

Measurement (:func:`term_gradients`): ``torch.autograd.grad`` of each weighted term on the step's own graph
(``retain_graph``), so no extra forward runs: no BatchNorm buffer moves, no random number is drawn (activation
checkpointing replays its saved random state), the SIGReg direction counter is untouched, and ``.grad`` is never
written. Under fp16 autocast each term is multiplied by the GradScaler's current scale before differentiation and the
gradients are divided by it after, as the optimizer's own backward does; ``L_vol`` is measured weighted by the beta in
force (the gradient the update actually receives) and divided by that beta.
"""

from __future__ import annotations

import math
import torch
from dataclasses import dataclass, field

RULES = ("cap_rho_max",)
CONFIG_KEYS = {"rule", "target_rho", "beta_max", "beta_min", "every_n_steps"}
#: Measured steps kept in the checkpoint's history (the full series is in the training logs): every measurement of a
#: 62,500-step run measured every 5 steps (12,500) fits.
HISTORY = 20_000


@dataclass
class BetaControl:
    target_rho: float
    beta_max: float
    beta_min: float = 0.0
    every_n_steps: int = 10
    rule: str = "cap_rho_max"
    beta: float = float("nan")
    measurements: int = 0
    non_finite: int = 0
    last_step: int = -1
    history: list[dict] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: dict, *, initial_beta: float) -> "BetaControl":
        cfg = dict(cfg)
        unknown = sorted(set(cfg) - CONFIG_KEYS)
        if unknown:
            raise ValueError(f"morphometric.beta_control: unknown keys {unknown}")
        control = cls(
            rule=str(cfg.get("rule", "cap_rho_max")),
            target_rho=float(cfg["target_rho"]),
            beta_max=float(cfg["beta_max"]),
            beta_min=float(cfg.get("beta_min", 0.0)),
            every_n_steps=int(cfg.get("every_n_steps", 10)),
        )
        if control.rule not in RULES:
            raise ValueError(f"morphometric.beta_control.rule must be one of {RULES}, got {control.rule!r}")
        if not (0 < control.target_rho < math.inf) or control.every_n_steps < 1:
            raise ValueError("beta_control needs 0 < target_rho < inf and every_n_steps >= 1")
        if not (0 <= control.beta_min <= control.beta_max < math.inf) or control.beta_max <= 0:
            raise ValueError("beta_control needs 0 <= beta_min <= beta_max < inf and beta_max > 0")
        if not (control.beta_min <= float(initial_beta) <= control.beta_max):
            raise ValueError(f"the initial beta_vol {initial_beta} lies outside [beta_min, beta_max]")
        control.beta = float(initial_beta)
        return control

    def config(self) -> dict:
        return {
            "rule": self.rule,
            "target_rho": self.target_rho,
            "beta_max": self.beta_max,
            "beta_min": self.beta_min,
            "every_n_steps": self.every_n_steps,
        }

    def due(self, step: int) -> bool:
        return int(step) % self.every_n_steps == 0

    def proposal(self, r: float) -> float:
        """The rule's beta for an unweighted ratio ``r`` (bounds applied)."""
        if not (r > 0 and math.isfinite(r)):
            raise ValueError(f"r must be finite and > 0, got {r}")
        return min(self.beta_max, max(self.beta_min, self.target_rho / r))

    def update(self, step: int, norms: dict) -> dict:
        """Apply the rule to one measurement (:func:`term_gradients` output); return the logged record."""
        before = self.beta
        record = {"step": int(step), "beta_before": before, "finite": bool(norms["finite"])}
        largest = max(norms["pred"], norms["reg"]) if norms["finite"] else float("nan")
        r = norms["vol_unweighted"] / largest if norms["finite"] and largest > 0 else float("nan")
        if math.isfinite(r) and r > 0:
            self.beta = self.proposal(r)
            self.measurements += 1
        else:
            self.non_finite += 1
            record["finite"] = False
        self.last_step = int(step)
        vol = norms["vol_unweighted"]
        record.update(
            beta=self.beta,
            r=r,
            rho_before=before * r,
            rho=self.beta * r,
            rho_vector_sum=self.beta * vol / norms["lejepa"] if norms["lejepa"] > 0 else float("nan"),
            rho_norm_sum=self.beta * vol / (norms["pred"] + norms["reg"]) if norms["finite"] else float("nan"),
            grad_pred=norms["pred"],
            grad_reg=norms["reg"],
            grad_lejepa=norms["lejepa"],
            grad_vol_unweighted=vol,
            cos_pred_reg=norms["cos_pred_reg"],
            cos_vol_lejepa=norms["cos_vol_lejepa"],
            loss_scale=norms["loss_scale"],
        )
        self.history = (self.history + [record])[-HISTORY:]
        return record

    def state_dict(self) -> dict:
        return {
            "config": self.config(),
            "beta": self.beta,
            "measurements": self.measurements,
            "non_finite": self.non_finite,
            "last_step": self.last_step,
            "history": list(self.history),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["config"] != self.config():
            raise ValueError(f"beta_control state {state['config']} differs from the module's {self.config()}")
        beta = float(state["beta"])
        if not (self.beta_min <= beta <= self.beta_max):
            raise ValueError(f"beta_control state beta {beta} lies outside its bounds")
        self.beta = beta
        self.measurements = int(state["measurements"])
        self.non_finite = int(state["non_finite"])
        self.last_step = int(state["last_step"])
        self.history = list(state["history"])


def world_mean(grads: list[torch.Tensor]) -> list[torch.Tensor]:
    """The mean over data-parallel ranks of per-rank gradients: the gradient the optimizer applies under DDP.

    Each rank differentiates its own share of a step (its subjects' mean losses, and for the gathered SIGReg the
    global statistic through its own samples); DDP averages those gradients, so the measured terms are averaged the
    same way before their norms are taken, and every rank sees the gradient a single process would on the whole
    batch. A no-op outside a process group of more than one rank."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return grads
    flat = torch.cat([g.flatten() for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat /= dist.get_world_size()
    out, start = [], 0
    for g in grads:
        out.append(flat[start : start + g.numel()].view_as(g))
        start += g.numel()
    return out


def _dot(a: list[torch.Tensor], b: list[torch.Tensor]) -> torch.Tensor:
    return sum((x.double() * y.double()).sum() for x, y in zip(a, b))


def term_gradients(
    terms: dict[str, torch.Tensor], params: list[torch.nn.Parameter], *, beta: float, loss_scale: float = 1.0
) -> dict:
    """Encoder gradient norms of ``pred = (1 - lambda) L_pred``, ``reg = lambda L_reg`` and the unweighted ``L_vol``.

    ``terms`` holds the three scalars of the step's graph (``vol`` unweighted). Each is differentiated with
    ``retain_graph`` (``vol`` as ``beta * vol``, then divided by ``beta``), after multiplication by ``loss_scale``;
    gradients are divided back, then averaged over data-parallel ranks (``world_mean``). At most two gradient sets are
    alive at once. Returns the norms, the norm of the LeJEPA vector sum, the cosines pred/reg and vol/LeJEPA, and
    whether every value is finite.
    """
    if beta <= 0:
        raise ValueError("term_gradients measures L_vol at the beta in force, which must be > 0")
    scale = float(loss_scale)

    def grads(loss: torch.Tensor, weight: float = 1.0) -> list[torch.Tensor]:
        out = torch.autograd.grad(loss * (weight * scale), params, retain_graph=True, allow_unused=True)
        return world_mean(
            [
                (torch.zeros_like(p, dtype=torch.float32) if g is None else g.detach().float() / (weight * scale))
                for g, p in zip(out, params)
            ]
        )

    pred = grads(terms["pred"])
    reg = grads(terms["reg"])
    n_pred, n_reg, d_pr = _dot(pred, pred).sqrt(), _dot(reg, reg).sqrt(), _dot(pred, reg)
    for x, y in zip(pred, reg):
        x.add_(y)
    del reg
    lejepa = pred
    n_lejepa = _dot(lejepa, lejepa).sqrt()
    vol = grads(terms["vol"], float(beta))
    n_vol, d_vl = _dot(vol, vol).sqrt(), _dot(vol, lejepa)
    del vol, lejepa
    values = {
        "pred": float(n_pred),
        "reg": float(n_reg),
        "lejepa": float(n_lejepa),
        "vol_unweighted": float(n_vol),
        "cos_pred_reg": float(d_pr / (n_pred * n_reg).clamp_min(1e-300)),
        "cos_vol_lejepa": float(d_vl / (n_vol * n_lejepa).clamp_min(1e-300)),
        "loss_scale": scale,
    }
    values["finite"] = all(math.isfinite(v) for v in values.values())
    return values
