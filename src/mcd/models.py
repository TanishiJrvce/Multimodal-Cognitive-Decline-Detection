"""Compact fusion model with a group head and a progression head, plus joint loss.

FusionNet takes three separate input tensors:
  feat   – handcrafted features (B, feat_dim)
  wavlm  – WavLM embeddings    (B, 768), zeros if audio modality dropped
  bert   – BERT embeddings     (B, 768), zeros if text modality dropped

Outputs:
  group_logit  (B,) – log-odds of dementia group membership
  prog_score   (B,) – relative progression / speech-change score (unitless, unbounded)

V1 FIX: modality masking is now explicit and independent per stream.
  Each stream is zeroed only when its own key is absent from mod_names.
  "audio" absent → zero WavLM only.
  "text"  absent → zero BERT only.
  "feat"  absent → zero handcrafted only.
  No cross-stream contamination.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionNet(nn.Module):
    """Three-stream fusion: handcrafted + WavLM + BERT → shared MLP → two heads.

    Small by design (~100 independent speakers):
      - 64-unit hidden layers
      - dropout 0.3
      - GELU activations
    """

    def __init__(self, feat_dim: int, wavlm_dim: int = 768, bert_dim: int = 768,
                 hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        # Per-modality encoders: LayerNorm → Dropout → Linear → GELU
        self.enc_feat  = nn.Sequential(
            nn.LayerNorm(feat_dim),  nn.Dropout(dropout),
            nn.Linear(feat_dim, hidden), nn.GELU())
        self.enc_wavlm = nn.Sequential(
            nn.LayerNorm(wavlm_dim), nn.Dropout(dropout),
            nn.Linear(wavlm_dim, hidden), nn.GELU())
        self.enc_bert  = nn.Sequential(
            nn.LayerNorm(bert_dim),  nn.Dropout(dropout),
            nn.Linear(bert_dim, hidden),  nn.GELU())

        # Shared fusion MLP
        self.shared = nn.Sequential(
            nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Dropout(dropout))

        # Task heads
        self.group_head = nn.Linear(hidden, 1)   # dementia vs comparison (logit)
        self.prog_head  = nn.Linear(hidden, 1)   # progression score (unitless)

    def forward(self, feat: torch.Tensor, wavlm: torch.Tensor,
                bert: torch.Tensor):
        z_feat  = self.enc_feat(feat)
        z_wavlm = self.enc_wavlm(wavlm)
        z_bert  = self.enc_bert(bert)
        z = self.shared(torch.cat([z_feat, z_wavlm, z_bert], dim=-1))
        return self.group_head(z).squeeze(-1), self.prog_head(z).squeeze(-1)


def apply_modality_mask(X_feat, X_wavlm, X_bert, mod_names: set):
    """Zero-out modality streams that are excluded.

    V1 FIX: Each stream is controlled INDEPENDENTLY by its own key.
      "feat"  absent → zero handcrafted features.
      "audio" absent → zero WavLM.
      "text"  absent → zero BERT.
    This replaces the original bug where "audio" absent also zeroed handcrafted features.
    """
    import numpy as np
    X_f = X_feat.copy()  if hasattr(X_feat,  'copy') else X_feat.clone()
    X_w = X_wavlm.copy() if hasattr(X_wavlm, 'copy') else X_wavlm.clone()
    X_b = X_bert.copy()  if hasattr(X_bert,  'copy') else X_bert.clone()

    if "feat" not in mod_names:
        if hasattr(X_f, 'fill_'):
            X_f = X_f.fill_(0.0)
        else:
            X_f = np.zeros_like(X_f)
    if "audio" not in mod_names:
        if hasattr(X_w, 'fill_'):
            X_w = X_w.fill_(0.0)
        else:
            X_w = np.zeros_like(X_w)
    if "text" not in mod_names:
        if hasattr(X_b, 'fill_'):
            X_b = X_b.fill_(0.0)
        else:
            X_b = np.zeros_like(X_b)
    return X_f, X_w, X_b


def joint_loss(logit: torch.Tensor, prog: torch.Tensor,
               y: torch.Tensor, pairs: list,
               batch_indices: list, lambda_rank: float = 0.5,
               margin: float = 0.0) -> torch.Tensor:
    """Compute joint classification + pairwise ranking loss.

    Args:
        logit:         (B,) group logits
        prog:          (B,) progression scores
        y:             (B,) binary labels (float)
        pairs:         list of (global_i, global_j) index pairs where i is
                       earlier than j (same speaker, defensible order,
                       strictly different rank bucket)
        batch_indices: list of global indices for the current batch
        lambda_rank:   weight on ranking loss (0 = classification only)
        margin:        minimum required prog[j] - prog[i]
    """
    # Classification loss (BCE)
    cls_loss = F.binary_cross_entropy_with_logits(logit, y.float())

    # Pairwise ranking loss (only if lambda_rank > 0 and pairs exist)
    if lambda_rank == 0 or not pairs:
        return cls_loss

    batch_set = {g: l for l, g in enumerate(batch_indices)}
    rank_losses = []
    for gi, gj in pairs:
        if gi in batch_set and gj in batch_set:
            li, lj = batch_set[gi], batch_set[gj]
            # prog[j] should be > prog[i] (later = higher progression)
            rank_losses.append(F.softplus(-(prog[lj] - prog[li] - margin)))
    if not rank_losses:
        return cls_loss

    rank_loss = torch.stack(rank_losses).mean()
    return cls_loss + lambda_rank * rank_loss


def speaker_aggregate(values, speakers):
    """Mean over all segments/recordings per speaker."""
    import pandas as pd
    return pd.Series(values).groupby(pd.Series(speakers).values).mean()


class SphericalBlockFusionNet(nn.Module):
    """Unified V4 Dual-Pathway PyTorch Neural Network extending FusionNet.

    Architecture:
      1. Pathway A (Wide & Deep Gated Block-Spherical Classification Network):
         - Projects each train-deconfounded speech foundation block onto the
           prior-weighted unit hypersphere: b_m / ||b_m||_2 * sqrt(w_m).
         - Encodes each block via a neural bottleneck (Linear -> LayerNorm -> GELU).
         - Computes recording-adaptive Gated Block-Attention weights
           alpha = Softmax(MLP([h_1, ..., h_M])) across foundation blocks.
         - Projects the attention-pooled representation through a GELU MLP onto
           the unit hypersphere (z_deep) so the deep nonlinear logit and the wide
           isotropic spherical cosine skip share identical geometric scale:
             group_logit = (1 - mlp_blend) * cos_logit + mlp_blend * mlp_logit
      2. Pathway B (Task-Disentangled Multimodal Progression Subnetwork):
         - Embeds a dedicated FusionNet (handcrafted speech-timing features +
           recording WavLM + BERT -> 64-unit shared GELU fusion -> aux group head
           + unitless longitudinal progression head) so pairwise longitudinal
           ranking does not compress prodromal 10-15 y pre-onset group logits.
    """

    def __init__(
        self,
        block_dims: list[int],
        prior_weights: list[float],
        feat_dim: int,
        wavlm_dim: int = 768,
        bert_dim: int = 768,
        cls_hidden: int = 32,
        prog_hidden: int = 64,
        dropout: float = 0.3,
        mlp_blend: float = 0.03,
    ):
        super().__init__()
        if len(block_dims) != len(prior_weights) or not block_dims:
            raise ValueError("block_dims and prior_weights must be non-empty and match in length")
        self.block_dims = [int(d) for d in block_dims]
        self.prior_weights = [float(w) for w in prior_weights]
        self.n_blocks = len(self.block_dims)
        self.cls_hidden = int(cls_hidden)
        self.mlp_blend = float(mlp_blend)

        prior_sqrt = torch.tensor(self.prior_weights, dtype=torch.float32).sqrt()
        self.register_buffer("prior_sqrt", prior_sqrt)

        self.block_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_in, self.cls_hidden, bias=False),
                nn.LayerNorm(self.cls_hidden),
                nn.GELU(),
            )
            for d_in in self.block_dims
        ])
        self.block_gate = nn.Sequential(
            nn.Linear(self.cls_hidden * self.n_blocks, self.cls_hidden),
            nn.LayerNorm(self.cls_hidden),
            nn.GELU(),
            nn.Linear(self.cls_hidden, self.n_blocks),
        )
        self.cls_mlp_head = nn.Sequential(
            nn.Linear(self.cls_hidden, self.cls_hidden),
            nn.LayerNorm(self.cls_hidden),
            nn.GELU(),
        )
        self.cls_mlp_out = nn.Linear(self.cls_hidden, 1)
        self.cosine_head = nn.Linear(sum(self.block_dims), 1)

        # Pathway B: Multimodal longitudinal progression subnetwork (FusionNet)
        self.prog_subnet = FusionNet(
            feat_dim=feat_dim,
            wavlm_dim=wavlm_dim,
            bert_dim=bert_dim,
            hidden=prog_hidden,
            dropout=dropout,
        )

    def _normalize_blocks(self, blocks: list[torch.Tensor]) -> list[torch.Tensor]:
        if len(blocks) != self.n_blocks:
            raise ValueError(f"Expected {self.n_blocks} blocks, received {len(blocks)}")
        return [
            F.normalize(b, p=2, dim=-1, eps=1e-12) * self.prior_sqrt[i]
            for i, b in enumerate(blocks)
        ]

    def forward_cls(self, blocks: list[torch.Tensor], return_details: bool = False):
        normed = self._normalize_blocks(blocks)
        x_cat = torch.cat(normed, dim=-1)
        h_list = [enc(b) for enc, b in zip(self.block_encoders, normed)]
        h_stack = torch.stack(h_list, dim=1)
        alpha = torch.softmax(self.block_gate(torch.cat(h_list, dim=-1)), dim=-1)
        z_attn = (h_stack * alpha.unsqueeze(-1)).sum(dim=1)
        z_deep = F.normalize(self.cls_mlp_head(z_attn), p=2, dim=-1, eps=1e-12)

        cos_logit = self.cosine_head(x_cat).squeeze(-1)
        mlp_logit = self.cls_mlp_out(z_deep).squeeze(-1)
        group_logit = (1.0 - self.mlp_blend) * cos_logit + self.mlp_blend * mlp_logit
        if return_details:
            return group_logit, dict(cos_logit=cos_logit, mlp_logit=mlp_logit, gates=alpha)
        return group_logit

    def forward(
        self,
        blocks: list[torch.Tensor],
        feat: torch.Tensor,
        wavlm: torch.Tensor,
        bert: torch.Tensor,
        return_details: bool = False,
    ):
        group_logit, cls_info = self.forward_cls(blocks, return_details=True)
        aux_group_logit, prog_score = self.prog_subnet(feat, wavlm, bert)
        if return_details:
            cls_info["aux_group_logit"] = aux_group_logit
            return group_logit, prog_score, cls_info
        return group_logit, prog_score


def fit_spherical_cls_pathway(
    model: SphericalBlockFusionNet,
    blocks_tr: list[torch.Tensor],
    y_tr: torch.Tensor,
    w_tr: torch.Tensor,
    c_reg: float = 30.0,
    lam_mlp: float = 0.015,
) -> dict:
    """Fit Pathway A strictly on outer-training tensors via isotropic-L2 L-BFGS.

    Stage 1 fits the wide unit-sphere cosine margin head under exact isotropic L2
    regularization (1 / (2 * C * sum(w_tr)), unpenalized intercept).
    Stage 2 fits the deep Per-Block Bottleneck Encoders, Gated Block-Attention,
    and unit-sphere GELU MLP under direct deep supervision (0.70 * BCE_mlp +
    0.30 * BCE_fused + lam_mlp * ||W_nl||_2^2) so both branches actively learn.
    """
    w_sum = w_tr.sum()
    lam_cos = 1.0 / (2.0 * float(c_reg) * float(w_sum.item()))
    model.train()

    opt_cos = torch.optim.LBFGS(
        list(model.cosine_head.parameters()),
        lr=1.0,
        max_iter=35,
        line_search_fn="strong_wolfe",
    )

    def closure_cos():
        opt_cos.zero_grad()
        normed = model._normalize_blocks(blocks_tr)
        lg = model.cosine_head(torch.cat(normed, dim=-1)).squeeze(-1)
        bce = (F.binary_cross_entropy_with_logits(lg, y_tr, reduction="none") * w_tr).sum() / w_sum
        loss = bce + lam_cos * model.cosine_head.weight.pow(2).sum()
        loss.backward()
        return loss

    loss_cos = float(opt_cos.step(closure_cos).detach().cpu().item())

    nl_names = ("block_encoders", "block_gate", "cls_mlp_head", "cls_mlp_out")
    nl_params = [
        p for n, p in model.named_parameters()
        if n.startswith(nl_names)
    ]
    nl_weights = [
        p for n, p in model.named_parameters()
        if n.startswith(nl_names) and p.ndim >= 2
    ]
    opt_nl = torch.optim.LBFGS(
        nl_params,
        lr=0.6,
        max_iter=30,
        history_size=12,
        line_search_fn="strong_wolfe",
    )

    def closure_nl():
        opt_nl.zero_grad()
        fused_lg, info = model.forward_cls(blocks_tr, return_details=True)
        mlp_lg = info["mlp_logit"]
        bce_mlp = (F.binary_cross_entropy_with_logits(mlp_lg, y_tr, reduction="none") * w_tr).sum() / w_sum
        bce_fus = (F.binary_cross_entropy_with_logits(fused_lg, y_tr, reduction="none") * w_tr).sum() / w_sum
        reg = float(lam_mlp) * sum(p.pow(2).sum() for p in nl_weights)
        loss = 0.70 * bce_mlp + 0.30 * bce_fus + reg
        loss.backward()
        return loss

    loss_nl = float(opt_nl.step(closure_nl).detach().cpu().item())
    return dict(loss_cosine_stage=loss_cos, loss_deep_stage=loss_nl)


def train_progression_epoch(
    subnet: FusionNet,
    opt: torch.optim.Optimizer,
    feat: torch.Tensor,
    wavlm: torch.Tensor,
    bert: torch.Tensor,
    y: torch.Tensor,
    pairs: list,
    rng,
    lam: float = 0.5,
    mod_drop_p: float = 0.2,
) -> dict:
    """Train Pathway B (FusionNet progression subnetwork) for one epoch."""
    import numpy as np

    subnet.train()
    order = rng.permutation(len(y))
    exposures = 0
    gradient_steps = 0
    losses = []
    for start in range(0, len(order), 32):
        bi = torch.as_tensor(order[start : start + 32], dtype=torch.long, device=y.device)
        drop_w = rng.random() < mod_drop_p
        drop_b = rng.random() < mod_drop_p
        cw = torch.zeros_like(wavlm[bi]) if drop_w else wavlm[bi]
        cb = torch.zeros_like(bert[bi]) if drop_b else bert[bi]
        aux_logit, _ = subnet(feat[bi], cw, cb)
        loss = F.binary_cross_entropy_with_logits(aux_logit, y[bi])
        if lam and pairs:
            take = rng.choice(len(pairs), size=min(16, len(pairs)), replace=False)
            pair = np.asarray(pairs, dtype=int)[take]
            pi = torch.as_tensor(pair.reshape(-1), dtype=torch.long, device=y.device)
            rw = torch.zeros_like(wavlm[pi]) if drop_w else wavlm[pi]
            rb = torch.zeros_like(bert[pi]) if drop_b else bert[pi]
            _, ps = subnet(feat[pi], rw, rb)
            ps = ps.reshape(-1, 2)
            loss = loss + float(lam) * F.softplus(-(ps[:, 1] - ps[:, 0])).mean()
            exposures += int(len(pair))
        opt.zero_grad()
        loss.backward()
        if subnet.prog_head.weight.grad is not None and float(subnet.prog_head.weight.grad.norm()) > 0.0:
            gradient_steps += 1
        opt.step()
        losses.append(float(loss.detach().cpu().item()))
    return dict(
        pair_exposures=exposures,
        ranking_gradient_steps=gradient_steps,
        loss=float(np.mean(losses)) if losses else 0.0,
    )
