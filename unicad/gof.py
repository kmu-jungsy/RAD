"""Gravitational Outlier Factor (GOF)
"""

import torch
import torch.nn.functional as F
import torch.nn as nn

import numpy as np

def get_dcfod_score(feat, means, device='cpu'):
    feat = torch.tensor(feat).to(device)

    # -----obtain all instances' distance to cluster centroids----- #
    xe = torch.unsqueeze(feat, 1) - means
    dist_to_centers = torch.sum(torch.mul(xe, xe), 2)
    dist = torch.sqrt(dist_to_centers)
    
    outlier_score, position = torch.min(dist, dim=1)
    for i in range(dist.shape[1]):
        pos = list(x for x in range(len(outlier_score)) if position[x] == i)
        if len(outlier_score[pos]) != 0:
            max_dist = max(outlier_score[pos])
            outlier_score[pos] = torch.div(outlier_score[pos], max_dist).to(device)
    
    return outlier_score.cpu().detach().numpy()

class GOFScorer():
    def __init__(self, device='cpu'):
        self.device = device

    def _to_tensor(self, x, dtype=torch.float32):
        if isinstance(x, torch.Tensor):
            return x.to(self.device)
        return torch.as_tensor(x, dtype=dtype, device=self.device)

    def _default_covars(self, n_components: int, n_dim: int):
        # diagonal covariances (identity) per component
        cv = torch.eye(n_dim, device=self.device, dtype=torch.float32)
        covars = np.tile(np.diag(cv.cpu().numpy()), (n_components, 1))
        return torch.from_numpy(covars).to(self.device)

    def get_score(self, feat, means, covars=None, weights=None, score_type='vector'):
        # Compute Gravitational Outlier Factor (GOF) score.
        # feat: (N, D), means: (K, D)
        feat = self._to_tensor(feat)
        means = self._to_tensor(means)

        if covars is None:
            covars = self._default_covars(means.shape[0], feat.shape[1])
        else:
            covars = self._to_tensor(covars)

        maha = self._mahalanobis_distance_mix_diag(feat, means, covars)

        if weights is None:
            _, indices = torch.min(maha, dim=1)
            weights = F.one_hot(indices.long(), num_classes=means.shape[0]).float().sum(dim=0) / feat.shape[0]
        weights = self._to_tensor(weights).reshape(1, -1)

        det_covars = torch.as_tensor(
            np.prod(covars.detach().cpu().numpy(), axis=1),
            device=self.device,
            dtype=torch.float32
        )
        braces = 1 + maha
        demon = torch.pi * torch.sqrt(det_covars) * braces
        forces = weights / demon

        delta = means.unsqueeze(0) - feat.unsqueeze(1)
        unit_vec = F.normalize(delta, p=2, dim=-1)
        vec_forces = forces.unsqueeze(2) * unit_vec

        if score_type == 'scalar':
            score = 1. / forces.sum(dim=1)
        elif score_type == 'vector':
            score = torch.norm(vec_forces.sum(dim=1), dim=-1)
        else:
            raise ValueError(f"Unknown score_type: {score_type}")

        return score.detach().cpu().numpy()
    



    def _mahalanobis_distance_mix_diag(self, X, means, covars):
        n_samples, _ = X.shape
        n_components = means.shape[0]
        result = torch.empty((n_samples, n_components), device=self.device, dtype=torch.float32)

        for c in range(n_components):
            mu = means[c]
            cv = covars[c]
            centred_X = X - mu
            inv_cov = 1.0 / cv
            result[:, c] = (centred_X * inv_cov * centred_X).sum(dim=1)

        return result
        
    def get_logp(self, feat, means, covars=None, weights=None):
        """Compute log p(z | Theta) via log-sum-exp for numerical stability.

        p(z) = sum_k  w_k / (pi * sqrt(det(Sigma_k)) * (1 + maha_{k}(z)))
        where maha_{k}(z) is diagonal Mahalanobis distance.
        Returns: (N,) numpy array.
        """
        feat = self._to_tensor(feat)
        means = self._to_tensor(means)

        if covars is None:
            covars = self._default_covars(means.shape[0], feat.shape[1])
        else:
            covars = self._to_tensor(covars)

        maha = self._mahalanobis_distance_mix_diag(feat, means, covars)  # (N, K)

        if weights is None:
            # same heuristic as get_score(): estimate weights from nearest-mean assignments
            _, indices = torch.min(maha, dim=1)
            weights = F.one_hot(indices.long(), num_classes=means.shape[0]).float().sum(dim=0) / feat.shape[0]
        weights = self._to_tensor(weights).reshape(1, -1)  # (1, K)

        # det for diagonal covariances: prod_j sigma_{k,j}
        det_covars = torch.prod(covars, dim=1).clamp_min(1e-12)  # (K,)

        # log F_{ik} = log w_k - [log pi + 0.5 log det(Sigma_k) + log(1 + maha_{ik})]
        log_w = torch.log(weights.clamp_min(1e-12))  # (1, K)
        log_pi = torch.log(torch.tensor(torch.pi, device=self.device, dtype=torch.float32))
        log_denom = (
            log_pi
            + 0.5 * torch.log(det_covars).reshape(1, -1)
            + torch.log1p(maha)
        )  # (N, K)

        log_forces = log_w - log_denom  # (N, K)
        logp = torch.logsumexp(log_forces, dim=1)  # (N,)
        return logp.detach().cpu().numpy()

