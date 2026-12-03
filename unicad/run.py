import glob
from tqdm import tqdm
import os, sys
current_file_path = os.path.abspath(__file__)
sys.path.append(os.path.dirname((current_file_path))+'/../')
import warnings
warnings.filterwarnings("ignore")
from adbench.run import RunPipeline
from pipeline import RunPipeline_unsup

from adbench.myutils import Utils

from fit import fit
from model import LitAutoEncoder
from gof import GOFScorer
from typing import Optional
from typing import Optional, Dict, Any, Tuple, List


from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score, davies_bouldin_score 

import torch
import numpy as np
import pandas as pd

from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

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

    def forward(self, x):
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
        # IMPORTANT: must match `train_velocity.py` where `depth` means
        # "number of residual blocks" (>=1), NOT (depth-1).
        for _ in range(max(int(depth), 1)):
            layers.append(ResBlock(hidden))
        layers.append(nn.LayerNorm(hidden))
        layers.append(nn.SiLU())
        layers.append(nn.Linear(hidden, self.d))
        self.net = nn.Sequential(*layers)

    def forward(self, zt: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # MUST match `train_velocity.py` exactly:
        #   - hard: cond is indices (long)
        #   - soft: cond is responsibilities / one-hot (float)
        #   - concat order: [zt, c, t_proj(t)]
        if self.cond_type == "hard":
            c = self.cond(cond.long())
        else:
            c = self.cond(cond.float())

        tp = self.t_proj(t.float())
        x = torch.cat([zt, c, tp], dim=-1)
        return self.net(x)


# ---------------------------
# Mixture extraction helpers
# ---------------------------


def _resolve_velocity_ckpt_path(velocity_dir: str, dataset_name: str, seed: int) -> str:
    return os.path.join(velocity_dir, f"velocity_{dataset_name}_seed{seed}.pt")



import pytorch_lightning as pl

from utils import CustomDataset
from utils import RowScaler


class Galaxy():
    meta_data = {
        'preprocess': "z-score", 
        'space': 'deep', 
        'clustering': 'Galaxy-S', 
    }

    def _ckpt_path(self):
        name = getattr(self, "dataset_name", "unknown")
        return os.path.join(self.ckpt_dir, f"{name}_seed{self.seed}.pt")

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # try to infer n_features for robust re-loading
        n_features = None
        if getattr(self, "feature_means_", None) is not None:
            try:
                n_features = int(np.asarray(self.feature_means_).shape[0])
            except Exception:
                n_features = None

        payload = {
            "meta": self.meta_data,
            "n_features": n_features,
            "feature_means": getattr(self, "feature_means_", None),
            "imputer_statistics": (None if getattr(self, "imputer", None) is None else getattr(self.imputer, "statistics_", None)),

            "k": self.k,
            "hidden_dim": self.hidden_dim,
            "l": self.l,
            "training_iters": self.training_iters,
            "score_type": self.score_type,

            "scaler_type": type(self.scaler).__name__,
            "scaler_state": getattr(self.scaler, "__dict__", None),

            "rep_model_state": self.rep_model.state_dict(),

            "clust_type": self.meta_data["clustering"],
        }

        if self.meta_data["clustering"] == "kmeans":
            payload["centers"] = self.clustering.cluster_centers_

        elif self.meta_data["clustering"] == "GMM":
            payload["gmm"] = {
                "means_": self.clustering.means_,
                "covariances_": self.clustering.covariances_,
                "weights_": self.clustering.weights_,
                "precisions_cholesky_": self.clustering.precisions_cholesky_,
            }

        elif self.meta_data["clustering"] in ["Galaxy-S", "Galaxy-V"]:
            payload["galaxy"] = self.clustering.__dict__

        torch.save(payload, path)

    def load(self, path):
        # NOTE: PyTorch>=2.6 defaults torch.load(..., weights_only=True) which breaks
        # checkpoints that include numpy/scaler objects. We explicitly set weights_only=False.
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        # restore meta + hyperparams
        self.meta_data = ckpt.get("meta", self.meta_data)
        self.k = ckpt.get("k", getattr(self, "k", 10))
        self.hidden_dim = ckpt.get("hidden_dim", getattr(self, "hidden_dim", 128))
        self.l = ckpt.get("l", getattr(self, "l", 0.01))
        self.training_iters = ckpt.get("training_iters", getattr(self, "training_iters", 3))
        self.score_type = 'vector'

        # restore NaN handling info (used in predict_score)
        self.feature_means_ = ckpt.get("feature_means", getattr(self, "feature_means_", None))
        imputer_stats = ckpt.get("imputer_statistics", None)
        if imputer_stats is not None:
            self.imputer = SimpleImputer(strategy="mean")
            # sklearn's SimpleImputer expects statistics_ to exist after fit; we set it directly
            self.imputer.statistics_ = np.asarray(imputer_stats)
        else:
            self.imputer = None

        # restore scaler
        scaler_type = ckpt.get("scaler_type", type(getattr(self, "scaler", StandardScaler())).__name__)
        if scaler_type == "StandardScaler":
            self.scaler = StandardScaler()
        elif scaler_type == "RowScaler":
            self.scaler = RowScaler()
        else:
            # fallback
            self.scaler = StandardScaler()

        if ckpt.get("scaler_state", None) is not None:
            try:
                self.scaler.__dict__.update(ckpt["scaler_state"])
            except Exception:
                pass

        # instantiate rep_model BEFORE load_state_dict
        n_features = ckpt.get("n_features", None)
        if n_features is None:
            # fall back to feature_means or imputer statistics
            if self.feature_means_ is not None:
                n_features = int(np.asarray(self.feature_means_).shape[0])
            elif imputer_stats is not None:
                n_features = int(np.asarray(imputer_stats).shape[0])
            else:
                raise RuntimeError(
                    "Checkpoint does not contain n_features / feature_means / imputer_statistics. "
                    "Cannot reconstruct Galaxy representation model."
                )

        self.rep_model = LitAutoEncoder(n_features, n_features, self.hidden_dim, self.hidden_dim, learning_rate=3e-3)
        self.rep_model.load_state_dict(ckpt["rep_model_state"])

        # restore clustering model
        clust_type = ckpt["clust_type"]
        if clust_type == "kmeans":
            self.clustering = type("KMeansStub", (), {})()
            self.clustering.cluster_centers_ = ckpt["centers"]
        elif clust_type == "GMM":
            self.clustering = type("GMMStub", (), {})()
            for k, v in ckpt["gmm"].items():
                setattr(self.clustering, k, v)
        elif clust_type in ["Galaxy-S", "Galaxy-V"]:
            self.clustering = type("GalaxyClustStub", (), {})()
            self.clustering.__dict__.update(ckpt["galaxy"])
        else:
            raise ValueError(f"Unknown clustering type in ckpt: {clust_type}")

        return self
    
    def __init__(self,
                 seed:int=42,
                 model_name:str='Galaxy',
                 k:int=10,
                 l=0.01,
                 hidden_dim=128,
                 training_iters=3,
                 score_type='vector',
                 preprocess='z-score',
                 pretrain=True,
                 abla_clust=None,
                 dataset_name=None,
                 ckpt_dir="checkpoints_vector",
                 velocity_dir: Optional[str] = None,
                 velocity_device: Optional[str] = None,
                 velocity_ode_steps: int = 3,
                 use_velocity_diff: bool = True,
                 ):
        self.seed = seed
        self.utils = Utils()
        self.model_name = model_name
        self.hidden_dim = hidden_dim
        self.l = l
        self.training_iters = training_iters
        self.score_type = score_type
        self.meta_data['preprocess'] = preprocess
        self.pretrain = pretrain
        self.abla_clust = abla_clust
        self.dataset_name = dataset_name
        self.ckpt_dir = ckpt_dir
        # --- velocity (rectified flow) for score-diff ---
        self.velocity_dir = velocity_dir or ckpt_dir
        self.velocity_device = velocity_device  # None -> infer in lazy loader
        self.velocity_ode_steps = int(velocity_ode_steps)
        self.use_velocity_diff = bool(use_velocity_diff)
        self._velocity_model = None
        self._velocity_meta = None
        # -------------------------------------------------

        
        self.k = k
        self.scorer = GOFScorer()
        
        if self.meta_data['space'] == 'deep':
            self.trainer = pl.Trainer(
                max_epochs=200, 
                accelerator='gpu', 
                devices=1, 
                enable_checkpointing=False,
                enable_progress_bar=False)
        if self.meta_data['preprocess'] == 'z-score':
            self.scaler = StandardScaler()
        elif self.meta_data['preprocess'] == 'row-norm':
            self.scaler = RowScaler()
        self.imputer = None
        self.feature_means_ = None
        # -------------------------------------------------------

    def fit(self, X_train, y_train=None):
        if not hasattr(self, "ckpt_dir"):
            self.ckpt_dir = "checkpoint_vector"

        ckpt_path = self._ckpt_path()
        if os.path.exists(ckpt_path):
            self.load(ckpt_path)
            print(f"[Galaxy] loaded checkpoint: {ckpt_path} (skip training)")
            return self
        
        # --- NaN/Inf preprocessing on train features ---
        X_train = np.asarray(X_train, dtype=np.float32)
        X_train = np.where(np.isfinite(X_train), X_train, np.nan)
        if y_train is not None:
            y_train = np.asarray(y_train)

            normal_mask = (y_train == 0)
            if normal_mask.sum() == 0:
                raise ValueError("No normal samples found in y_train.")

            X_train = X_train[normal_mask]
            y_train = y_train[normal_mask]
        # store per-feature means for test-time filling
        self.feature_means_ = np.nanmean(X_train, axis=0)
        self.feature_means_ = np.where(np.isfinite(self.feature_means_), self.feature_means_, 0.0)
        if np.isnan(X_train).any():
            self.imputer = SimpleImputer(strategy='mean')
            X_train = self.imputer.fit_transform(X_train)
            if hasattr(self.imputer, 'statistics_'):
                stats = np.asarray(self.imputer.statistics_, dtype=np.float32)
                stats = np.where(np.isfinite(stats), stats, 0.0)
                self.imputer.statistics_ = stats
                self.feature_means_ = stats
        else:
            self.imputer = None
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        # ------------------------------------------------
        
        if self.meta_data['preprocess'] is not None:
            self.scaler = self.scaler.fit(X_train)
            X_train = self.scaler.transform(X_train)
            
        self.rep_model = LitAutoEncoder(X_train.shape[1], X_train.shape[1], self.hidden_dim, self.hidden_dim, learning_rate=3e-3)
        
        if self.meta_data['space'] == 'deep':
            train_loader = DataLoader(CustomDataset(X_train), batch_size=1024, shuffle=True)
            
            # pretrain
            if self.pretrain:
                self.trainer.fit(self.rep_model, train_loader)
                
                print('pretrain done !!!!!')
            
            X = self.get_embedding(X_train).detach().numpy()
        elif self.meta_data['space'] == 'input':
            X = X_train

        if self.meta_data['clustering'] == 'kmeans':
            self.clustering = MiniBatchKMeans(
                n_clusters=self.k, 
                random_state=self.seed, 
                n_init='auto',
            ).fit(X)
        elif self.meta_data['clustering'] == 'GMM':
            self.clustering = GaussianMixture(
                n_components=self.k,
                random_state=self.seed,
            ).fit(X)
        elif self.meta_data['clustering'] == 'Galaxy-S':
            from em import GalaxyBase_SMM
            self.clustering = GalaxyBase_SMM(
                self.rep_model,
                k=self.k,
                l=self.l,
                seed=self.seed, 
                iters=self.training_iters,
                version='vector',
                abla_clust=self.abla_clust,
                score_type=self.score_type,
                ).fit(X_train)
        # elif self.meta_data['clustering'] == 'Galaxy-V':
        #     from em import GalaxyBase_SMM
        #     self.clustering = GalaxyBase_SMM(
        #         self.rep_model,
        #         k=self.k,
        #         l=self.l,
        #         seed=self.seed, 
        #         iters=self.training_iters,
        #         version='vector',
        #         ).fit(X_train)
        self.save(ckpt_path)
        print(f"[Galaxy] saved checkpoint: {ckpt_path}")
        return self
    
    def get_embedding(self, X, device='cpu'):
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)
        self.rep_model.to(device)
        embed = self.rep_model(X.to(torch.float32))[0]
        return embed


    def _lazy_load_velocity(self) -> None:
        """Load velocity checkpoint once (lazy). If not found, leave _velocity_model as None."""
        if self._velocity_model is not None or (self._velocity_meta is not None and self._velocity_meta.get("missing", False)):
            return
    
        vpath = _resolve_velocity_ckpt_path(self.velocity_dir, self.dataset_name, self.seed)
        if not os.path.exists(vpath):
            self._velocity_meta = {"missing": True, "path": vpath}
            return
    
        payload = torch.load(vpath, map_location="cpu")
        # Support multiple formats:
        #  1) {"model_cfg": {...}, "state_dict": ...}
        #  2) {"meta": {...}, "state_dict": ...}  (what train_velocity.py saves)
        #  3) flat keys {"d":..., "K":..., ..., "state_dict": ...}
        if isinstance(payload, dict) and "model_cfg" in payload:
            cfg = payload["model_cfg"]
            d = int(cfg["d"]); K = int(cfg["K"])
            hidden = int(cfg.get("hidden", 256))
            depth = int(cfg.get("depth", 2))
            cond_dim = int(cfg.get("cond_dim", 32))
            cond_type = str(cfg.get("cond_type", "soft"))
            component_norm = bool(cfg.get("component_norm", False))
            state_dict = payload.get("state_dict", payload.get("model_state", payload.get("state")))
        elif isinstance(payload, dict) and "meta" in payload:
            cfg = payload["meta"]
            d = int(cfg["d"]); K = int(cfg["K"])
            hidden = int(cfg.get("hidden", 256))
            depth = int(cfg.get("depth", 2))
            cond_dim = int(cfg.get("cond_dim", 32))
            cond_type = str(cfg.get("cond_type", "soft"))
            component_norm = bool(cfg.get("component_norm", False))
            state_dict = payload.get("state_dict", payload.get("model_state", payload.get("state")))
        elif isinstance(payload, dict):
            d = int(payload["d"]); K = int(payload["K"])
            hidden = int(payload.get("hidden", 256))
            depth = int(payload.get("depth", 2))
            cond_dim = int(payload.get("cond_dim", 32))
            cond_type = str(payload.get("cond_type", "soft"))
            component_norm = bool(payload.get("component_norm", False))
            state_dict = payload.get("state_dict", payload.get("model_state", payload.get("state")))
        else:
            raise ValueError(f"Unexpected velocity checkpoint type: {type(payload)} at {vpath}")

        if state_dict is None:
            raise KeyError(f"Velocity checkpoint at {vpath} does not contain a state_dict/model_state/state field.")
    
        # Default device: follow scorer device unless user overrides.
        dev = self.velocity_device
        if dev is None:
            scorer_dev = str(getattr(self.scorer, "device", "cpu"))
            dev = "cuda" if (torch.cuda.is_available() and scorer_dev.startswith("cuda")) else "cpu"
    
        model = VelocityNet(d=d, K=K, hidden=hidden, depth=depth, cond_dim=cond_dim, cond_type=cond_type).to(dev)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
    
        self._velocity_model = model
        self._velocity_meta = {
            "path": vpath,
            "d": d, "K": K,
            "hidden": hidden, "depth": depth,
            "cond_dim": cond_dim, "cond_type": cond_type,
            "component_norm": component_norm,
        }
    
    @torch.no_grad()
    def _rectify_embeddings(self, z: torch.Tensor, means: torch.Tensor, covars: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """
        Apply the learned velocity ODE to move z toward the normal distribution in the *same embedding space*.
        Returns rectified embeddings on self.scorer.device (or None if velocity is missing).
        """
        self._lazy_load_velocity()
        if self._velocity_model is None:
            return None
    
        meta = self._velocity_meta or {}
        model = self._velocity_model
        dev = next(model.parameters()).device
    
        z = z.to(dev)
        means = means.to(dev)
        covars_dev = covars.to(dev) if covars is not None else None
    
        # Determine per-sample component index k by (diag) Mahalanobis (or Euclidean if covars is None)
        diff = z[:, None, :] - means[None, :, :]
        if covars_dev is None:
            maha = (diff * diff).sum(dim=-1)
            cov_diag = None
        else:
            if covars_dev.dim() == 3:
                cov_diag = torch.diagonal(covars_dev, dim1=-2, dim2=-1)  # [K, d]
            else:
                cov_diag = covars_dev  # [K, d]
            maha = (diff * diff / (cov_diag[None, :, :] + 1e-6)).sum(dim=-1)
    
        k = torch.argmin(maha, dim=1)  # [B]
    
        # Conditioning matches train_velocity.py: hard => index, soft => one-hot vector.
        if meta.get("cond_type", "soft") == "hard":
            cond = k
        else:
            cond = F.one_hot(k, num_classes=means.shape[0]).float()
    
        # Optional component-wise whitening (must match training)
        if meta.get("component_norm", False) and cov_diag is not None:
            mu = means[k]
            std = torch.sqrt(cov_diag[k] + 1e-6)
            zt = (z - mu) / std
        else:
            mu = None
            std = None
            zt = z
    
        steps = int(self.velocity_ode_steps)
        dt = 1.0 / float(steps)
        for i in range(steps):
            t = torch.full((zt.shape[0], 1), float(i) * dt, device=dev, dtype=zt.dtype)
            v = model(zt, t, cond)
            zt = zt + dt * v
    
        if mu is not None and std is not None:
            zt = zt * std + mu
    
        return zt.to(self.scorer.device)

    def predict_score(self, X):
        
        # --- Baseline: identical to the official UniCAD implementation ---
        if self.meta_data['preprocess'] is not None:
            X = self.scaler.transform(X)

        if self.meta_data['space'] == 'deep':
            X = self.get_embedding(X).detach().numpy()
        else:
            pass

        if self.meta_data['clustering'] in ['GMM']:
            c = self.clustering.means_
        elif self.meta_data['clustering'] == 'kmeans':
            c = self.clustering.cluster_centers_
        elif self.meta_data['clustering'] in ["Galaxy-S", "Galaxy-V"]:
            c = self.clustering.means

        if not isinstance(c, torch.Tensor):
            c = torch.from_numpy(c)
        c = c.cpu().detach()

        X_t = torch.from_numpy(X)

        assert not torch.isnan(X_t).any()
        assert not torch.isnan(c).any()

        if self.score_type in ['vector', 'scalar']:
            score_raw = self.scorer.get_score(X_t, c, score_type=self.score_type)
        else:
            raise ValueError(f"Unknown score_type: {self.score_type}")

        # --- Optional: velocity score-diff on top of the baseline ---
        # NOTE: This block does not change baseline behavior when disabled.
        if self.use_velocity_diff and self.score_type in ['vector', 'scalar']:
            z = X_t.to(torch.float32).to(self.scorer.device)
            means = c.to(torch.float32).to(self.scorer.device)
            z_rect = self._rectify_embeddings(z, means, covars=None)

            if z_rect is not None:
                if self.score_type == 'vector':
                    score_rect = self.scorer.get_score(
                        z_rect, means, covars=None, weights=None, score_type='vector'
                    )
                    return score_rect - score_raw

                elif self.score_type == 'scalar':
                    # log-likelihood discrepancy (equivalently, NLL difference)
                    logp_raw  = self.scorer.get_logp(z,      means, covars=None, weights=None)
                    logp_rect = self.scorer.get_logp(z_rect, means, covars=None, weights=None)
                    # larger => more anomalous (same direction as your vector diff setup)
                    return logp_rect - logp_raw
        return score_raw



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--velocity_dir", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--noise", type=str, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--pseudo_scale", type=float, default=None)
    args = parser.parse_args()
    pl.seed_everything(42)
    
    ONLY_TABULAR = True
    DEBUG = True
    suffix = f"latest"
    
    if ONLY_TABULAR:
        # Only run UniCAD (Customized) without executing the built-in ADBench baselines.
        pipeline = RunPipeline_unsup(suffix='ADBench', parallel='unsupervise', realistic_synthetic_mode=None, noise_type=None,
                                     only_customized=True, customized_model_key='Customized')
        results = pipeline.run_tabular(clf=Galaxy, velocity_dir=args.velocity_dir, dataset=args.dataset)

        df = pd.DataFrame(results)
        df.to_csv(f'results/galaxy_tabular_{args.dataset}.csv', index=None)
        exit()

    
    if DEBUG:
        X_train = np.random.randn(1000, 20)
        y_train = np.random.choice([0, 1], 1000)
        X_test = np.random.randn(100, 20)
        
        model = Galaxy(seed=42, model_name='Galaxy') 
        model.fit(X_train, None) 
        score = model.predict_score(X_test) 
        print(score)
        
        # customized model on customized dataset
        dataset = {}
        dataset['X'] = np.random.randn(1000, 20)
        dataset['y'] = np.random.choice([0, 1], 1000)
        
        dataset = np.load('data/Classical/38_thyroid.npz')
        pipeline = RunPipeline_unsup(suffix='ADBench', parallel='unsupervise', realistic_synthetic_mode=None, noise_type=None,
                                     only_customized=True, customized_model_key='Customized')
        adp = RunPipeline(suffix='ADBench', parallel='unsupervise', realistic_synthetic_mode=None, noise_type=None)
        results = pipeline._run_adbench(adp, dict(dataset), clf=Galaxy)
        print(results)
        
        dataset = np.load('data/Classical/2_annthyroid.npz')
        pipeline = RunPipeline_unsup(suffix='ADBench', parallel='unsupervise', realistic_synthetic_mode=None, noise_type=None,
                                     only_customized=True, customized_model_key='Customized')
        adp = RunPipeline(suffix='ADBench', parallel='unsupervise', realistic_synthetic_mode=None, noise_type=None)
        results = pipeline._run_adbench(adp, dict(dataset), clf=Galaxy)
        print(results)
    else:
        pipeline = RunPipeline_unsup(suffix='ADBench', parallel='unsupervise', realistic_synthetic_mode=None, noise_type=None,
                                    only_customized=True, customized_model_key='Customized')
        results = pipeline.run(clf=Galaxy)
        print(results)
        
        df = pd.DataFrame(results)
        df.to_csv('results/galaxy_latest.csv', index=None)
       
    
        