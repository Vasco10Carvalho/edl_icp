import torch


def edl_expected_ce(alpha, y):
    """Expected cross-entropy under Dir(alpha): psi(S) - psi(alpha_y)."""
    S = alpha.sum(-1)
    return torch.digamma(S) - torch.digamma(alpha.gather(1, y[:, None])[:, 0])


def edl_kl(alpha, y):
    """KL(Dir(alpha~) || Dir(1)) with the target-class evidence removed (Sensoy et al. 2018)."""
    B = alpha.shape[-1]
    oh = torch.nn.functional.one_hot(y, B).to(alpha.dtype)
    a = oh + (1 - oh) * alpha
    S = a.sum(-1, keepdim=True)
    kl = (torch.lgamma(S[:, 0]) - torch.lgamma(torch.tensor(float(B))) - torch.lgamma(a).sum(-1)
          + ((a - 1) * (torch.digamma(a) - torch.digamma(S))).sum(-1))
    return kl


def edl_loss(alpha, y, kl_coef):
    return (edl_expected_ce(alpha, y) + kl_coef * edl_kl(alpha, y)).mean()
