# fuzzy_network.py
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Running standardization into [0, 1]
# ============================================================

class RunningStandardizer01(nn.Module):
    """Standardize each feature with running mean/var, then map to [0,1] via sigmoid.

    This puts chaos and attribute scores into a comparable numeric space without
    learning an arbitrary affine scaler that can distort semantics.
    """

    def __init__(self, dim: int, momentum: float = 0.05, eps: float = 1e-5):
        super().__init__()
        self.momentum = float(momentum)
        self.eps = float(eps)

        # Sensible defaults for inputs already in [0,1]
        self.register_buffer("running_mean", torch.full((dim,), 0.5))
        self.register_buffer("running_var", torch.full((dim,), 0.0625))  # (0.25)^2
        self.register_buffer("num_updates", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def _update(self, x: torch.Tensor) -> None:
        # x: [B, dim]
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)

        m = self.momentum
        self.running_mean.mul_(1.0 - m).add_(m * batch_mean)
        self.running_var.mul_(1.0 - m).add_(m * batch_var)
        self.num_updates.add_(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            self._update(x.detach())

        z = (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)
        return torch.sigmoid(z)


# ============================================================
# Fuzzy membership functions
# ============================================================

class FuzzyMembership(nn.Module):
    """
    Computes low / medium / high membership for each input.
    """

    def __init__(self, num_inputs: int):
        super().__init__()

        # centers
        self.c_low = nn.Parameter(torch.full((num_inputs,), 0.2))
        self.c_mid = nn.Parameter(torch.full((num_inputs,), 0.5))
        self.c_high = nn.Parameter(torch.full((num_inputs,), 0.8))

        # widths
        self.sigma = nn.Parameter(torch.full((num_inputs,), 0.15))

    def gaussian(self, x, c, s):
        return torch.exp(-0.5 * ((x - c) / (s + 1e-6)) ** 2)

    def forward(self, x):
        """
        x: [B, num_inputs]
        returns: [B, num_inputs * 3]
        """
        low = self.gaussian(x, self.c_low, self.sigma)
        mid = self.gaussian(x, self.c_mid, self.sigma)
        high = self.gaussian(x, self.c_high, self.sigma)

        return torch.cat([low, mid, high], dim=1)


# ============================================================
# Chaos & Clues Fuzzy Neural Network
# ============================================================

class ChaosCluesFNN(nn.Module):
    """
    Neuro-fuzzy inference without hard rules.
    """

    def __init__(
        self,
        num_attributes: int,
        momentum: float = 0.05,
    ):
        super().__init__()

        self.num_inputs = num_attributes + 1  # chaos + attributes

        self.standardizer = RunningStandardizer01(self.num_inputs, momentum=float(momentum))

        self.membership = FuzzyMembership(self.num_inputs)

        # reasoning layer (interpretable)
        self.reasoner = nn.Linear(self.num_inputs * 3, 1)

        # Hard constraint: prevent the model from learning a negative weight for the
        # "chaos:high" membership feature.
        self.enforce_chaos_high_nonneg = True
        self.enforce_constraints()

    def enforce_constraints(self) -> None:
        """Project parameters onto the constraint set.

        We clamp the reasoner weights corresponding to the chaos membership features:
        - chaos:high cannot be negative (high chaos should not push benign)
        - chaos:low cannot be positive (low chaos should not push melanoma)
        """

        if not getattr(self, "enforce_chaos_high_nonneg", False):
            return

        # mu layout: [low(0..n-1), mid(n..2n-1), high(2n..3n-1)]
        # chaos is input index 0
        chaos_low_idx = 0
        chaos_high_idx = 2 * self.num_inputs
        with torch.no_grad():
            self.reasoner.weight[:, chaos_low_idx].clamp_(max=0.0)
            self.reasoner.weight[:, chaos_high_idx].clamp_(min=0.0)

    def forward(self, chaos, attributes):
        """
        chaos: [B]
        attributes: [B, num_attributes]
        """

        if chaos.dim() == 1:
            chaos = chaos.unsqueeze(1)

        x = torch.cat([chaos, attributes], dim=1)

        # put chaos and attributes into comparable [0,1] range
        x = self.standardizer(x)

        # fuzzy memberships
        mu = self.membership(x)

        # reasoning
        logits = self.reasoner(mu)

        return logits, mu


class RuleBasedFuzzy(nn.Module):
    """Deterministic rule model.

    Rules:
      1) if chaos < chaos_threshold -> benign
      2) if chaos >= chaos_threshold and no attribute >= attr_high_threshold -> benign
      3) if chaos >= chaos_threshold and any attribute >= attr_high_threshold -> melanoma

    Outputs:
      logits: shape [B, 1]
      rules:  shape [B, 3]  (chaos_high, any_attr_high, melanoma_rule)
    """

    def __init__(
        self,
        chaos_threshold: float = 0.5,
        attr_high_threshold: float = 0.07,
        logit_mag: float = 5.0,
    ):
        super().__init__()
        self.chaos_threshold = float(chaos_threshold)
        self.attr_high_threshold = float(attr_high_threshold)
        self.logit_mag = float(logit_mag)

    def forward(self, chaos: torch.Tensor, attributes: torch.Tensor):
        if chaos.dim() == 2 and chaos.shape[1] == 1:
            chaos = chaos[:, 0]
        elif chaos.dim() != 1:
            chaos = chaos.view(-1)

        if attributes.dim() != 2:
            attributes = attributes.view(attributes.shape[0], -1)

        chaos_high = chaos >= self.chaos_threshold
        max_attr = attributes.max(dim=1).values
        any_attr_high = max_attr >= self.attr_high_threshold

        melanoma_rule = chaos_high & any_attr_high
        logits = torch.where(
            melanoma_rule,
            torch.full_like(chaos, self.logit_mag),
            torch.full_like(chaos, -self.logit_mag),
        ).unsqueeze(1)

        rules = torch.stack(
            [chaos_high.float(), any_attr_high.float(), melanoma_rule.float()], dim=1
        )
        return logits, rules
