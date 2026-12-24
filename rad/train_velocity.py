#!/usr/bin/env python3
"""
UniCAD velocity training (TRAIN ONLY)

Trains a rectified-flow VelocityNet for each saved Galaxy mixture checkpoint found in --ckpt_dir
and saves velocity checkpoints into --out_dir.

This script does NOT evaluate AUC. Evaluation is handled by ADBench via run.py (Galaxy.predict_score()).

Key fixes vs buggy draft:
- Removed accidental @dataclass decorating a function (dataclass must decorate a class).
- Unified everything to torch (sampling, pseudo generation) to match the training loop.
- Added missing typing import List.
- Added pseudo_dist="studentt" support (plus a couple common options).
"""

import os
import random
import re
import argparse
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def seed_everything(seed: int, deterministic: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        # 더 느려질 수 있지만 재현성↑
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass


# ---------------------------
# Checkpoint parsing
# ---------------------------

def _to_numpy(x):
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    # lists / tuples
    return np.asarray(x)


def load_mixture_from_checkpoint(path: str) -> Dict[str, np.ndarray]:
    """
    Robustly extract mixture params from a UniCAD/Galaxy checkpoint.

    Returns dict with keys: "means", "covars", "weights"
      - means:   [K, d]
      - covars:  [K, d] (diag) or [K, d, d] (full) or None
      - weights: [K] or None
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    # Common layouts:
    # 1) {"galaxy": { ... "means":..., "covars":..., "weights":... }, ...}
    # 2) {"galaxy": { ... }, "clust_type": "Galaxy-S"} where galaxy dict is GalaxyBase_SMM.__dict__
    # 3) Direct keys (rare): {"means":..., "covars":..., "weights":...}
    src = None
    if isinstance(ckpt, dict) and "galaxy" in ckpt and isinstance(ckpt["galaxy"], dict):
        src = ckpt["galaxy"]
    else:
        src = ckpt

    means = src.get("means", None)
    covars = src.get("covars", None)
    weights = src.get("weights", None)

    # Some variants store as sklearn-ish names
    if means is None and "means_" in src:
        means = src["means_"]
    if covars is None and "covariances_" in src:
        covars = src["covariances_"]
    if weights is None and "weights_" in src:
        weights = src["weights_"]

    means = _to_numpy(means)
    covars = _to_numpy(covars)
    weights = _to_numpy(weights)

    if means is None:
        raise RuntimeError(f"Could not find mixture means in checkpoint: {path}")

    means = means.astype(np.float32)
    if covars is not None:
        covars = covars.astype(np.float32)
    if weights is not None:
        weights = weights.astype(np.float32)

    return {"means": means, "covars": covars, "weights": weights}


# ---------------------------
# Torch sampling / pseudo data
# ---------------------------

def sample_normal_from_mixture(
    means: torch.Tensor,
    covars: Optional[torch.Tensor],
    weights: Optional[torch.Tensor],
    n: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample z1 ~ mixture. Returns (z1, k_ids).

    means:   [K, d]
    covars:  [K, d] (diag) or [K, d, d] (full) or None (=> identity)
    weights: [K] or None (=> uniform)
    """
    means = means.to(device)
    K, d = means.shape

    if weights is None:
        k = torch.randint(low=0, high=K, size=(n,), device=device)
    else:
        w = weights.to(device).clamp_min(0)
        w = w / (w.sum() + 1e-12)
        k = torch.multinomial(w, num_samples=n, replacement=True)

    mu = means[k]  # [n, d]

    if covars is None:
        eps = torch.randn(n, d, device=device)
        return mu + eps, k

    covars = covars.to(device)
    if covars.ndim == 2:
        # diag
        std = covars[k].clamp_min(1e-12).sqrt()
        eps = torch.randn(n, d, device=device)
        return mu + eps * std, k
    elif covars.ndim == 3:
        # full: sample using Cholesky per component
        # Precompute chol for each component once per call (K is small)
        chol = torch.linalg.cholesky(covars.clamp_min(1e-12))
        eps = torch.randn(n, d, device=device).unsqueeze(-1)  # [n, d, 1]
        L = chol[k]  # [n, d, d]
        z = mu + (L @ eps).squeeze(-1)
        return z, k
    else:
        raise ValueError(f"Unexpected covars shape: {tuple(covars.shape)}")


def make_pseudo(z1: torch.Tensor, scale: float, dist: str = "normal") -> torch.Tensor:
    """
    Create pseudo anomaly z0 from normal z1: z0 = z1 + scale * noise.
    """
    dist = dist.lower()
    if dist == "normal":
        noise = torch.randn_like(z1)
    elif dist == "cauchy":
        # heavy tailed; clamp to avoid insane outliers
        noise = torch.distributions.Cauchy(0.0, 1.0).sample(z1.shape).to(z1.device)
        noise = noise.clamp(-25.0, 25.0)
    elif dist in ("studentt", "student-t", "t"):
        # df=2 is heavy-tailed; clamp for stability
        noise = torch.distributions.StudentT(df=2.0).sample(z1.shape).to(z1.device)
        noise = noise.clamp(-25.0, 25.0)
    elif dist == "laplace":
        noise = torch.distributions.Laplace(0.0, 1.0).sample(z1.shape).to(z1.device)
        noise = noise.clamp(-25.0, 25.0)
    else:
        raise ValueError(f"Unknown pseudo_dist: {dist}")
    return z1 + float(scale) * noise


def component_whiten(z: torch.Tensor, means: torch.Tensor, covars: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """
    Component-wise whitening used by some UniCAD variants:
      z_norm = (z - mean_k) / sqrt(covar_k)   (diag covars)
    For full covars, uses Cholesky solve.
    """
    mu = means[k]
    if covars.ndim == 2:
        std = covars[k].clamp_min(1e-12).sqrt()
        return (z - mu) / std
    elif covars.ndim == 3:
        # Solve L y = (z-mu), where cov = L L^T
        L = torch.linalg.cholesky(covars.clamp_min(1e-12))[k]
        v = (z - mu).unsqueeze(-1)
        y = torch.linalg.solve_triangular(L, v, upper=False).squeeze(-1)
        return y
    else:
        raise ValueError(f"Unexpected covars shape: {tuple(covars.shape)}")


# ---------------------------
# Velocity network
# ---------------------------

class ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class VelocityNet(nn.Module):
    """
    v_theta(z_t, t, cond) -> velocity in R^d
    cond can be:
      - hard component id k -> embedding
      - soft responsibilities r (length K) -> linear projection
    """
    def __init__(self, d: int, K: int, hidden: int = 512, depth: int = 4,
                 cond_dim: int = 32, cond_type: str = "hard"):
        super().__init__()
        self.d = int(d)
        self.K = int(K)
        self.cond_type = cond_type

        if cond_type == "hard":
            self.cond = nn.Embedding(self.K, cond_dim)
            cond_in_dim = cond_dim
        elif cond_type == "soft":
            # IMPORTANT: Linear(in_features=K, out_features=cond_dim)
            self.cond = nn.Linear(self.K, cond_dim, bias=False)
            cond_in_dim = cond_dim
        else:
            raise ValueError(f"Unknown cond_type: {cond_type}")

        self.t_proj = nn.Sequential(
            nn.Linear(1, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        in_dim = self.d + cond_in_dim + cond_dim
        layers: List[nn.Module] = [nn.Linear(in_dim, hidden), nn.SiLU()]
        # depth is "number of residual blocks" (>=1)
        for _ in range(max(int(depth), 1)):
            layers.append(ResBlock(hidden))
        layers.append(nn.LayerNorm(hidden))
        layers.append(nn.SiLU())
        layers.append(nn.Linear(hidden, self.d))
        self.net = nn.Sequential(*layers)

    def forward(self, zt: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if self.cond_type == "hard":
            c = self.cond(cond.long())
        else:
            c = self.cond(cond.float())

        tp = self.t_proj(t.float())
        x = torch.cat([zt, c, tp], dim=-1)
        return self.net(x)


# ---------------------------
# Training
# ---------------------------

@dataclass
class TrainConfig:
    ckpt_dir: str
    out_dir: str
    steps: int = 20000
    batch_size: int = 1024
    lr: float = 1e-4
    hidden: int = 256
    depth: int = 2
    cond_dim: int = 32
    cond_type: str = "soft"  # "soft" or "hard"
    pseudo_scale: float = 0.5
    pseudo_dist: str = "studentt"  # normal / cauchy / studentt / laplace
    component_norm: bool = True
    device: str = "cuda"
    only_dataset_regex: Optional[str] = None
    skip_existing: bool = False
    use_seed: int = 1
    log_every: int = 100


def _velocity_ckpt_path(out_dir: str, dataset_name: str, seed: int) -> str:
    # must match Galaxy loader expectation: f"{dataset}_seed{seed}.pt"
    return os.path.join(out_dir, f"velocity_{dataset_name}")


def train_velocity_for_checkpoint(dataset_name: str, ckpt_path: str, cfg: TrainConfig) -> str:
    mix = load_mixture_from_checkpoint(ckpt_path)
    means_np, covars_np, weights_np = mix["means"], mix["covars"], mix["weights"]

    K, d = means_np.shape

    device = torch.device(cfg.device)
    means = torch.from_numpy(means_np).to(device)
    covars = torch.from_numpy(covars_np).to(device) if covars_np is not None else None
    weights = torch.from_numpy(weights_np).to(device) if weights_np is not None else None

    model = VelocityNet(
        d=d, K=K,
        hidden=cfg.hidden, depth=cfg.depth,
        cond_dim=cfg.cond_dim, cond_type=cfg.cond_type
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    model.train()
    for step in range(1, cfg.steps + 1):
        z1, k = sample_normal_from_mixture(means, covars, weights, cfg.batch_size, device=device)
        z0 = make_pseudo(z1, scale=cfg.pseudo_scale, dist=cfg.pseudo_dist)

        # cond: keep k fixed. For soft, use one-hot vector.
        if cfg.cond_type == "hard":
            cond = k
        else:
            cond = F.one_hot(k, num_classes=K).float()

        # optional component whitening (must match inference)
        if cfg.component_norm and covars is not None:
            z0n = component_whiten(z0, means, covars, k)
            z1n = component_whiten(z1, means, covars, k)
        else:
            z0n, z1n = z0, z1

        t = torch.rand(cfg.batch_size, 1, device=device)
        zt = (1 - t) * z0n + t * z1n
        v_target = (z1n - z0n)

        v_pred = model(zt, t, cond)
        loss = F.mse_loss(v_pred, v_target)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if cfg.log_every > 0 and step % cfg.log_every == 0:
            print(f"[{dataset_name}] step {step}/{cfg.steps}  loss={loss.item():.6f}")

    out_path = _velocity_ckpt_path(cfg.out_dir, dataset_name, cfg.use_seed)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "meta": {
                "dataset": dataset_name,
                "seed": cfg.use_seed,
                "d": d,
                "K": K,
                "hidden": cfg.hidden,
                "depth": cfg.depth,
                "cond_dim": cfg.cond_dim,
                "cond_type": cfg.cond_type,
                "pseudo_scale": cfg.pseudo_scale,
                "pseudo_dist": cfg.pseudo_dist,
                "component_norm": cfg.component_norm,
            },
        },
        out_path,
    )
    return out_path


def _iter_ckpts(ckpt_dir: str):
    # Galaxy.save uses ckpt_dir/{dataset_name} (no extension)
    # But allow .pt/.pth too.
    for fn in sorted(os.listdir(ckpt_dir)):
        if fn.startswith("."):
            continue
        path = os.path.join(ckpt_dir, fn)
        if os.path.isdir(path):
            continue
        yield fn, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--cond_dim", type=int, default=32)
    ap.add_argument("--cond_type", type=str, default="hard", choices=["soft", "hard"])
    ap.add_argument("--pseudo_scale", type=float, default=0.5)
    ap.add_argument("--pseudo_dist", type=str, default="studentt",
                    choices=["normal", "cauchy", "studentt", "laplace"])
    ap.add_argument("--no_component_norm", action="store_true")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--only_dataset_regex", type=str, default=None)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--use_seed", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=1000)
    args = ap.parse_args()

    cfg = TrainConfig(
        ckpt_dir=args.ckpt_dir,
        out_dir=args.out_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden=args.hidden,
        depth=args.depth,
        cond_dim=args.cond_dim,
        cond_type=args.cond_type,
        pseudo_scale=args.pseudo_scale,
        pseudo_dist=args.pseudo_dist,
        component_norm=not args.no_component_norm,
        device=args.device,
        only_dataset_regex=args.only_dataset_regex,
        skip_existing=args.skip_existing,
        use_seed=args.use_seed,
        log_every=args.log_every,
    )

    patt = re.compile(cfg.only_dataset_regex) if cfg.only_dataset_regex else None

    any_run = False
    for dataset_name, ckpt_path in _iter_ckpts(cfg.ckpt_dir):
        seed_everything(cfg.use_seed, deterministic=True)
        if patt and not patt.search(dataset_name):
            continue
        # Avoid re-training if velocity ckpt already exists
        out_path = _velocity_ckpt_path(cfg.out_dir, dataset_name, cfg.use_seed)
        if cfg.skip_existing and os.path.exists(out_path):
            print(f"[SKIP] velocity exists: {out_path}")
            continue

        any_run = True
        print(f"=== Training velocity for {dataset_name} seed{cfg.use_seed} ===")
        saved = train_velocity_for_checkpoint(dataset_name, ckpt_path, cfg)
        print(f"[OK] saved velocity ckpt: {saved}")

    if not any_run:
        raise SystemExit("No checkpoints matched (check --ckpt_dir and --only_dataset_regex).")


if __name__ == "__main__":
    main()
