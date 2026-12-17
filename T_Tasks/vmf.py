
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Modified Bessel function approximation
# ============================================================

def log_bessel_i(v, x, terms=50):
    """
    Approximate log(I_v(x)) using a series expansion
    and log-sum-exp for numerical stability.
    """
    if not torch.is_tensor(x):
        x = torch.tensor(x, dtype=torch.float32)

    if not torch.is_tensor(v):
        v = torch.tensor(v, dtype=torch.float32, device=x.device)

    x = x.unsqueeze(-1)

    k = torch.arange(
        terms,
        dtype=torch.float32,
        device=x.device
    )

    log_coef = (
        (2 * k + v) * torch.log(x / 2)
        - (
            torch.lgamma(k + 1)
            + torch.lgamma(k + v + 1)
        )
    )

    max_log_coef = log_coef.max(dim=-1, keepdim=True)[0]

    sum_exp = torch.exp(
        log_coef - max_log_coef
    ).clamp_max(1e7).sum(dim=-1)

    return (
        max_log_coef.squeeze(-1)
        + torch.log(sum_exp)
    )


# ============================================================
# 2. vMF log-normalization constant
# ============================================================

def vmf_logpartition(d, kappa):
    """
    Computes log C_d(kappa).

    d: embedding dimension
    kappa: concentration parameter
    """
    s = 0.5 * d - 1

    log_I = log_bessel_i(s, kappa)

    if torch.isnan(log_I).any():
        raise ValueError("NaN detected in log Bessel function")

    log_C = (
        -0.5 * d * np.log(2 * np.pi)
        + s * kappa.clamp_min(1e-7).log()
        - log_I
    )

    return log_C


# ============================================================
# 3. vMF log probability density
# ============================================================

def vmf_log_prob(x, mu, kappa):
    """
    Computes log p(x | mu, kappa).

    x:     (..., D), unit vectors
    mu:    (..., D), unit mean directions
    kappa: (..., 1), concentration parameters
    """
    d = x.shape[-1]

    cosine = (x * mu).sum(dim=-1, keepdim=True)
    cosine = cosine.clamp(-1.0, 1.0)

    return (
        vmf_logpartition(d, kappa)
        + kappa * cosine
    )


# ============================================================
# 4. vMF projection head
# ============================================================

class VMFProjectionHead(nn.Module):
    """
    Maps encoder features into:
      mu:    normalized mean direction
      kappa: positive concentration parameter
    """

    def __init__(
        self,
        input_dim,
        embedding_dim,
        num_layer1=2,
    ):
        super().__init__()

        layers = []

        if num_layer1 > 0:
            layers.extend([
                nn.Linear(input_dim, embedding_dim),
                nn.BatchNorm1d(embedding_dim),
                nn.ReLU(inplace=True)
            ])

            for _ in range(num_layer1 - 1):
                layers.extend([
                    nn.Linear(embedding_dim, embedding_dim),
                    nn.BatchNorm1d(embedding_dim),
                    nn.ReLU(inplace=True)
                ])

            input_dim = embedding_dim

        self.net = (
            nn.Sequential(*layers)
            if layers else nn.Identity()
        )

        # Mean direction head
        self.mean = nn.Linear(input_dim, embedding_dim)

        # Concentration head
        self.kappa = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, 1),
            nn.Softplus()
        )

    def forward(self, x):
        x = self.net(x)
        mu = F.normalize(
            self.mean(x),
            p=2,
            dim=-1
        )

        # Faithfully preserves the original repository's
        kappa = self.kappa(x)

        return mu, kappa
