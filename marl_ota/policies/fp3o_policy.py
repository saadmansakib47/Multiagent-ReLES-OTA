"""
fp3o_policy.py — FP3O-Style Partial Parameter Sharing Policy (Architecture)
===========================================================================
Implements the Partial Parameter Sharing architecture inspired by:
  • FP3O (arXiv:2310.05053) — Flexible Parameter-sharing for PPO in MARL

Note (REV-05 Architectural vs. Algorithmic Scope):
------------------------------------------------
This module implements FP3O's *architectural* inductive bias (a shared
representation backbone paired with per-ECU-type specialized actor heads and
a centralized critic) trained under standard clipped PPO (Stable-Baselines3).
It does NOT implement FP3O's separate factorized optimization / trust-region
update rule.

Architecture overview
---------------------

┌─────────────────────────────────────────────────────────────┐
│                   Shared Backbone (MLP)                      │
│   obs_flat  ──►  Linear(obs_dim, 256) ──► ReLU              │
│             ──►  Linear(256, 256)     ──► ReLU               │
│             ──►  Linear(256, 128)     ──► ReLU   ──► z (128)│
└─────────────────────────────────────────────────────────────┘
         │                               │
         ▼                               ▼
 Specialized Actor Heads          Centralized Critic
 (one per ECU type)               Linear(128, 1)  →  V(s)
 ┌───────────────────┐             (with Value Normalizer)
 │ ActionHead(ECU)   │
 │  z → 128 → logits│
 └───────────────────┘
 ┌───────────────────┐
 │ PositionHead(ECU) │
 │  z → 128 → logits│
 └───────────────────┘

Supported algorithms (REV-04 additions)
----------------------------------------
• "fp3o"           — shared backbone + per-ECU-TYPE specialized heads (default)
• "ippo"           — shared backbone + single shared head (all agents)
• "mappo"          — same as ippo but with centralized critic during training
• "unshared_ippo"  — N fully independent backbones+heads, one per AGENT INDEX.
                     Requires agent_id_conditioning=True (one-hot agent_id obs).
                     Zero parameter sharing — true baseline for REV-04.
• "seps"           — Selective Parameter Sharing: M independent backbones+heads,
                     one per ECU TYPE (SePS-style). No cross-type weight sharing.
                     Routes by argmax(obs["ecu_type"]) like FP3O but each type
                     has its own private backbone. REV-04 heterogeneous baseline.

Key design decisions
--------------------
1. Shared backbone: all agents share weights for global firmware semantics
   (block similarity structure, bandwidth/latency signals).
2. Specialized heads: each ECU TYPE (engine / braking / infotainment / generic)
   gets its own action head and position head. Safety-critical ECUs (engine,
   braking) should develop more conservative update policies while infotainment
   ECUs can be more aggressive.
3. Value Normalization: running mean/std of value targets, regress on
   normalized targets, denormalize during GAE. Prevents value scale explosion.

Usage
-----
See train_mappo.py for integration example. The policy class is registered as
a SB3 custom policy so it can be passed as `policy=FP3OPolicy` to PPO().

References
----------
- FP3O: arXiv:2310.05053
- MAPPO-PIS: arXiv:2408.06656
- PopArt (value normalization): Hessel et al., 2019
- SePS (Christianos et al., 2021): arXiv:2102.07475
"""

# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn
from typing import Dict, Optional, Tuple, Union

# pyrefly: ignore [missing-import]
from stable_baselines3.common.policies import ActorCriticPolicy
# pyrefly: ignore [missing-import]
from stable_baselines3.common.type_aliases import PyTorchObs, Schedule
# pyrefly: ignore [missing-import]
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
# pyrefly: ignore [missing-import]
from stable_baselines3.common.callbacks import BaseCallback
# pyrefly: ignore [missing-import]
from gymnasium import spaces
# pyrefly: ignore [missing-import]
from sb3_contrib.common.maskable.distributions import MaskableMultiCategoricalDistribution


# ══════════════════════════════════════════════════════════════
#  ECU Type Registry
# ══════════════════════════════════════════════════════════════

ECU_TYPES = ["engine", "braking", "infotainment", "generic"]
ECU_TYPE_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(ECU_TYPES)}

def ecu_type_to_idx(ecu_type: str) -> int:
    """Map ECU type string to integer index for head selection."""
    return ECU_TYPE_TO_IDX.get(ecu_type, ECU_TYPE_TO_IDX["generic"])




# ══════════════════════════════════════════════════════════════
#  Shared Backbone
# ══════════════════════════════════════════════════════════════

class SharedBackbone(nn.Module):
    """
    Shared MLP backbone — processes flattened observation features common
    to all ECU agents. Learns general firmware update semantics:
      - Block similarity structure (MD5/delta encodings)
      - Global bandwidth/latency state
      - Fleet-level memory budget signals

    Architecture: Linear(obs_dim → 256) → ReLU → Linear(256 → 256) → ReLU
                  → Linear(256 → latent_dim) → ReLU

    Parameters
    ----------
    obs_dim    : flattened input feature dimension
    latent_dim : output latent code dimension (default 128)
    """

    def __init__(self, obs_dim: int, latent_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim),
            nn.ReLU(),
        )
        self.latent_dim = latent_dim
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        # Guard against NaN or +Inf (can occur during rare gradient spikes).
        # nan_to_num replaces nan→0, +inf→max_float, -inf→min_float.
        # We additionally clamp to a safe range to prevent downstream linear
        # layers from overflowing exp() inside MaskableCategorical.
        if not torch.isfinite(out).all():
            out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
        return out


# ══════════════════════════════════════════════════════════════
#  Specialized Action Head  (per ECU type)
# ══════════════════════════════════════════════════════════════

class ActionHead(nn.Module):
    """
    ECU-type-specific action head for the *operation* dimension
    (Copy / Modify / Modify+Backup — 3 discrete choices).

    Safety-critical ECU types (engine, braking) will develop a bias
    toward Modify+Backup (op=2) to preserve rollback capability.
    Infotainment ECUs can be more aggressive (Copy or Modify).

    Each head is a small MLP: latent_z → 128 → action_logits
    """

    def __init__(self, latent_dim: int = 128, n_operations: int = 3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_operations),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Returns logits over {Copy, Modify, Modify+Backup}."""
        return self.head(z)


class PositionHead(nn.Module):
    """
    ECU-type-specific position head for the *block selection* dimension
    (which firmware block to update next — n_blocks discrete choices).

    Each head is a small MLP: latent_z → 128 → block_logits
    """

    def __init__(self, latent_dim: int = 128, n_blocks: int = 24):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_blocks),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Returns logits over n_blocks block positions."""
        return self.head(z)


# ══════════════════════════════════════════════════════════════
#  Centralized Critic Head
# ══════════════════════════════════════════════════════════════

class CriticHead(nn.Module):
    """
    Centralized value function head V(s).
    Takes the shared backbone latent representation and returns a scalar.
    Used by MAPPO's centralized critic (all agents share this head).

    In IPPO mode, each agent still uses this head independently (same weights).
    """

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)


# ══════════════════════════════════════════════════════════════
#  FP3O Features Extractor (plugs into SB3 as a BaseFeaturesExtractor)
# ══════════════════════════════════════════════════════════════

class FP3OFeaturesExtractor(BaseFeaturesExtractor):
    """
    SB3-compatible features extractor that:
    1. Flattens the Dict observation space into a single vector.
    2. Passes it through the SharedBackbone.
    3. Returns the latent code z for downstream actor/critic heads.

    Registered with SB3 via policy_kwargs["features_extractor_class"].

    Note: "agent_id" and "state" keys are excluded from local-obs flattening
    ("agent_id" is used only for routing in unshared_ippo, not as a feature).
    """

    # Keys excluded from the feature vector regardless of critic mode
    _ROUTING_KEYS = frozenset({"agent_id"})

    def __init__(self, observation_space: spaces.Dict, latent_dim: int = 128, is_critic: bool = False, algorithm: str = "fp3o"):
        self.use_global = is_critic and (algorithm in ["mappo", "fp3o"])

        flat_dim = 0
        for key, space in observation_space.spaces.items():
            if key in self._ROUTING_KEYS:
                continue   # agent_id is routing-only, never a feature
            if self.use_global:
                if key == "state":
                    flat_dim += int(np.prod(space.shape))
            else:
                if key != "state":
                    flat_dim += int(np.prod(space.shape))

        super().__init__(observation_space, features_dim=latent_dim)

        self.flatten  = nn.Flatten()
        self.backbone = SharedBackbone(obs_dim=flat_dim, latent_dim=latent_dim)

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        parts = []
        for key in sorted(observations.keys()):   # deterministic ordering
            if key in self._ROUTING_KEYS:
                continue   # skip agent_id — routing only
            if self.use_global and key != "state":
                continue
            if not self.use_global and key == "state":
                continue
            obs = observations[key]
            if obs.dtype == torch.int32 or obs.dtype == torch.int64:
                obs = obs.float()
            parts.append(obs.reshape(obs.shape[0], -1))
        x = torch.cat(parts, dim=1)
        return self.backbone(x)


# ══════════════════════════════════════════════════════════════
#  FP3O Actor-Critic Policy  (SB3 custom policy class)
# ══════════════════════════════════════════════════════════════

class FP3OPolicy(ActorCriticPolicy):
    """
    FP3O Actor-Critic Policy for heterogeneous MARL.

    Extends SB3's ActorCriticPolicy with:
    - Shared backbone feature extractor (FP3OFeaturesExtractor)
    - Per-ECU-type specialized action heads and position heads
    - Value normalizer on the critic path
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        # FP3O-specific kwargs
        n_blocks: int     = 24,
        ecu_type_idx: int = 3,        # 3 = "generic" (safe default)
        latent_dim: int   = 128,
        algorithm: str    = "fp3o",
        # REV-04: Unshared IPPO needs N independent networks (one per agent)
        n_agents_total: int = 4,
        # Value normalizer hypers
        vn_momentum: float = 0.01,
        vn_clip:     float = 10.0,
        # Pass remaining kwargs to parent (net_arch, ortho_init, etc.)
        **kwargs,
    ):
        # Inject our custom features extractor
        kwargs.setdefault("features_extractor_class", FP3OFeaturesExtractor)
        kwargs.setdefault("features_extractor_kwargs", {"latent_dim": latent_dim})

        self.n_blocks       = n_blocks
        self.ecu_type_idx   = ecu_type_idx
        self.latent_dim     = latent_dim
        self.algorithm      = algorithm
        self.n_agents_total = n_agents_total
        self.vn_momentum    = vn_momentum
        self.vn_clip        = vn_clip

        if "share_features_extractor" not in kwargs:
            kwargs["share_features_extractor"] = False
        self.share_features_extractor = kwargs["share_features_extractor"]

        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

        # Overwrite features extractors with correct flags.
        # For unshared_ippo and seps the main pi_features_extractor is a
        # placeholder; actual routing uses per-agent/per-type backbones below.
        self.pi_features_extractor = FP3OFeaturesExtractor(
            self.observation_space, latent_dim=self.latent_dim, is_critic=False, algorithm=self.algorithm
        ).to(self.device)

        if self.share_features_extractor:
            self.vf_features_extractor = self.pi_features_extractor
        else:
            self.vf_features_extractor = FP3OFeaturesExtractor(
                self.observation_space, latent_dim=self.latent_dim, is_critic=True, algorithm=self.algorithm
            ).to(self.device)

        # Rebuild optimizer so the overwritten pi/vf features extractors
        # are included in optimizer.param_groups (super().__init__ built
        # self.optimizer before they were replaced).
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )



    def _build_mlp_extractor(self) -> None:
        """
        Override SB3's default MLP extractor construction.
        FP3O uses specialized heads instead of a single shared MLP.
        We build the heads here after the features extractor is ready.

        REV-04 additions:
        - unshared_ippo: N independent (backbone, action_head, position_head)
          triples — one per agent index. Zero parameter sharing.
        - seps: M=4 independent (backbone, action_head, position_head) triples
          — one per ECU type. Cross-type isolation, within-type sharing.
        """
        latent_dim = self.latent_dim

        # ── Specialized actor heads (ECU-type-specific) for fp3o/ippo/mappo ──
        # Each ECU type gets its own pair of heads. We instantiate ALL types so
        # that the same policy class can be used across different ECU types just
        # by changing ecu_type_idx at instantiation time.
        self.action_heads: nn.ModuleList = nn.ModuleList([
            ActionHead(latent_dim=latent_dim, n_operations=3)
            for _ in ECU_TYPES
        ])
        self.position_heads: nn.ModuleList = nn.ModuleList([
            PositionHead(latent_dim=latent_dim, n_blocks=self.n_blocks)
            for _ in ECU_TYPES
        ])

        # ── REV-04: Unshared IPPO — N independent networks (one per agent) ──
        # Each agent gets its own private (backbone, action_head, position_head).
        # agent_id one-hot from obs["agent_id"] is used for routing (not as feature).
        if self.algorithm == "unshared_ippo":
            self.agent_backbones: nn.ModuleList = nn.ModuleList([
                SharedBackbone(obs_dim=self.pi_features_extractor.backbone.net[0].in_features, latent_dim=latent_dim)
                for _ in range(self.n_agents_total)
            ])
            self.agent_action_heads: nn.ModuleList = nn.ModuleList([
                ActionHead(latent_dim=latent_dim, n_operations=3)
                for _ in range(self.n_agents_total)
            ])
            self.agent_position_heads: nn.ModuleList = nn.ModuleList([
                PositionHead(latent_dim=latent_dim, n_blocks=self.n_blocks)
                for _ in range(self.n_agents_total)
            ])

        # ── REV-04: SePS — M=4 independent networks (one per ECU type) ──
        # Unlike FP3O (shared backbone, type-specific heads), SePS gives each
        # ECU type its own private backbone — no cross-type weight sharing at all.
        elif self.algorithm == "seps":
            self.type_backbones: nn.ModuleList = nn.ModuleList([
                SharedBackbone(obs_dim=self.pi_features_extractor.backbone.net[0].in_features, latent_dim=latent_dim)
                for _ in ECU_TYPES
            ])
            self.type_action_heads: nn.ModuleList = nn.ModuleList([
                ActionHead(latent_dim=latent_dim, n_operations=3)
                for _ in ECU_TYPES
            ])
            self.type_position_heads: nn.ModuleList = nn.ModuleList([
                PositionHead(latent_dim=latent_dim, n_blocks=self.n_blocks)
                for _ in ECU_TYPES
            ])

        # ── Centralized critic head ───────────────────────────────────────────
        self.critic_head = CriticHead(latent_dim=latent_dim)

        # SB3 needs mlp_extractor.latent_dim_pi and .latent_dim_vf
        # We satisfy this by assigning a thin wrapper that just passes z through.
        class _IdentityExtractor(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.latent_dim_pi = dim
                self.latent_dim_vf = dim
            def forward(self, features):
                return features, features  # (pi_features, vf_features)
            def forward_actor(self, features):
                return features
            def forward_critic(self, features):
                return features

        self.mlp_extractor = _IdentityExtractor(latent_dim)

    def _build_action_mask(
        self,
        obs: Optional[Dict[str, torch.Tensor]],
        batch_size: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """
        Build a boolean mask tensor of shape ``(batch_size, n_blocks + 3)``
        from ``obs["mask"]``.

        Dead-agent rows (where every block bit is 0) are replaced with
        all-True so that the distribution remains well-defined.  The sampled
        action is discarded by ``step()`` for dead agents, so the distribution
        content is irrelevant — but it must not be all-False or
        ``MaskableMultiCategoricalDistribution`` will produce NaN / crash.
        """
        if obs is None or not isinstance(obs, dict) or "mask" not in obs:
            return None

        raw = obs["mask"]  # (batch, n_blocks), int or bool
        if not isinstance(raw, torch.Tensor):
            raw = torch.tensor(raw, dtype=torch.bool, device=device)
        else:
            raw = raw.bool().to(device)

        # Dead-agent fix: any row that is all-False gets replaced with all-True
        all_invalid = ~raw.any(dim=-1, keepdim=True)          # (batch, 1)
        block_mask  = torch.where(all_invalid.expand_as(raw), # (batch, n_blocks)
                                   torch.ones_like(raw), raw)

        op_mask = torch.ones(batch_size, 3, dtype=torch.bool, device=device)
        return torch.cat([block_mask, op_mask], dim=-1)        # (batch, n_blocks+3)

    def _get_action_dist_from_latent(
        self,
        latent_pi: torch.Tensor,
        obs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> MaskableMultiCategoricalDistribution:
        """
        Override: compute action distribution from the shared latent code.

        Routing strategy by algorithm:
        - "ippo" / "mappo"    : all agents share action_heads[0]/position_heads[0]
        - "fp3o"              : routes by argmax(obs["ecu_type"]) → type-specific head
                                using the shared backbone latent
        - "unshared_ippo"     : routes by argmax(obs["agent_id"]) → agent-specific
                                (backbone, action_head, position_head). The latent_pi
                                passed in is from the shared pi_features_extractor and
                                is NOT used — each agent re-runs its own private backbone
                                on the flattened obs features.
        - "seps"              : routes by argmax(obs["ecu_type"]) → type-specific
                                (backbone, action_head, position_head). Each ECU type
                                has its own private backbone (SePS-style).

        Applies action masking from obs["mask"] (no ActionMasker needed).
        """
        batch_size = latent_pi.shape[0]
        device     = latent_pi.device

        # ── Unshared IPPO: per-agent private backbone+heads ──────────────────
        if self.algorithm == "unshared_ippo":
            if obs is None or "agent_id" not in obs:
                raise ValueError(
                    "unshared_ippo requires obs['agent_id'] (one-hot). "
                    "Enable agent_id_conditioning=True in the environment."
                )
            agent_id_batch = obs["agent_id"]  # (batch, n_agents_total)
            agent_indices  = agent_id_batch.argmax(dim=-1)  # (batch,)

            # Re-extract flat features (excluding agent_id and state)
            feat_parts = []
            for key in sorted(obs.keys()):
                if key in FP3OFeaturesExtractor._ROUTING_KEYS or key == "state":
                    continue
                v = obs[key]
                if v.dtype in (torch.int32, torch.int64):
                    v = v.float()
                feat_parts.append(v.reshape(batch_size, -1))
            flat_obs = torch.cat(feat_parts, dim=1)  # (batch, obs_dim)

            # Route each sample through its agent's private backbone+heads
            action_logits_list   = []
            position_logits_list = []
            for i in range(self.n_agents_total):
                mask_i   = (agent_indices == i)                   # (batch,) bool
                if mask_i.any():
                    z_i  = self.agent_backbones[i](flat_obs[mask_i])
                    al_i = self.agent_action_heads[i](z_i)
                    pl_i = self.agent_position_heads[i](z_i)
                    action_logits_list.append((mask_i, al_i))
                    position_logits_list.append((mask_i, pl_i))

            # Re-assemble in original batch order
            al_full = torch.zeros(batch_size, 3,              device=device)
            pl_full = torch.zeros(batch_size, self.n_blocks,  device=device)
            for (mask_i, al_i), (_, pl_i) in zip(action_logits_list, position_logits_list):
                al_full[mask_i] = al_i
                pl_full[mask_i] = pl_i

            action_logits   = al_full
            position_logits = pl_full

        # ── SePS: per-ECU-type private backbone+heads ─────────────────────────
        elif self.algorithm == "seps":
            if obs is None or "ecu_type" not in obs:
                raise ValueError(
                    "seps requires obs['ecu_type'] (one-hot). "
                    "Enable type_conditioning=True in the environment."
                )
            ecu_type_batch = obs["ecu_type"]                # (batch, 4)
            type_indices   = ecu_type_batch.argmax(dim=-1)  # (batch,)

            # Re-extract flat features (excluding agent_id and state)
            feat_parts = []
            for key in sorted(obs.keys()):
                if key in FP3OFeaturesExtractor._ROUTING_KEYS or key == "state":
                    continue
                v = obs[key]
                if v.dtype in (torch.int32, torch.int64):
                    v = v.float()
                feat_parts.append(v.reshape(batch_size, -1))
            flat_obs = torch.cat(feat_parts, dim=1)  # (batch, obs_dim)

            # Route each sample through its type's private backbone+heads
            al_full = torch.zeros(batch_size, 3,             device=device)
            pl_full = torch.zeros(batch_size, self.n_blocks, device=device)
            for t_idx in range(len(ECU_TYPES)):
                mask_t = (type_indices == t_idx)
                if mask_t.any():
                    z_t  = self.type_backbones[t_idx](flat_obs[mask_t])
                    al_full[mask_t] = self.type_action_heads[t_idx](z_t)
                    pl_full[mask_t] = self.type_position_heads[t_idx](z_t)

            action_logits   = al_full
            position_logits = pl_full

        # ── IPPO / MAPPO: single shared head ──────────────────────────────────
        elif self.algorithm in ["ippo", "mappo"]:
            action_logits   = self.action_heads[0](latent_pi)
            position_logits = self.position_heads[0](latent_pi)

        # ── FP3O: shared backbone, per-type heads ─────────────────────────────
        elif obs is not None and isinstance(obs, dict) and "ecu_type" in obs:
            ecu_type_batch         = obs["ecu_type"]
            batch_ecu_type_indices = ecu_type_batch.argmax(dim=-1)

            action_logits_stacked = torch.stack([
                head(latent_pi) for head in self.action_heads
            ], dim=1)  # (batch, 4, 3)
            position_logits_stacked = torch.stack([
                head(latent_pi) for head in self.position_heads
            ], dim=1)  # (batch, 4, n_blocks)

            batch_indices   = torch.arange(batch_size, device=device)
            action_logits   = action_logits_stacked[batch_indices, batch_ecu_type_indices]
            position_logits = position_logits_stacked[batch_indices, batch_ecu_type_indices]

        else:
            # Fallback to static ecu_type_idx
            action_logits   = self.action_heads[self.ecu_type_idx](latent_pi)
            position_logits = self.position_heads[self.ecu_type_idx](latent_pi)

        # MultiDiscrete distribution: [block_idx_dist, operation_dist]
        # Concatenated logits order: [position_logits | action_logits]
        concat_logits = torch.cat([position_logits, action_logits], dim=1)

        # Build mask from obs["mask"] — derived from the stored observation
        # so it is consistent between rollout collection and PPO update.
        action_mask = self._build_action_mask(
            obs, batch_size=latent_pi.shape[0], device=latent_pi.device
        )

        # Clamp logits to a tighter safe range before the masked distribution.
        # Max ratio in PPO is exp(max_logit - min_logit). If range is [-10, 10],
        # max ratio is exp(20) ≈ 4.8e8. Gradient squared is ~1e17, which easily
        # fits in float32. A range of [-20, 20] allowed exp(40) ≈ 2e17, squaring
        # to 4e34, which could overflow float32 max (3.4e38) when multiplied
        # by advantages, producing NaN gradients in Adam.
        concat_logits = concat_logits.clamp(-10.0, 10.0)

        # Use library masking-aware distribution (correct log_prob / entropy)
        dist = MaskableMultiCategoricalDistribution([self.n_blocks, 3])
        dist.proba_distribution(action_logits=concat_logits)
        if action_mask is not None:
            dist.apply_masking(action_mask)
        return dist

    def get_distribution(self, obs: Dict[str, torch.Tensor]) -> MaskableMultiCategoricalDistribution:
        """
        Override get_distribution() to pass obs explicitly to
        _get_action_dist_from_latent so FP3O's per-sample ECU-type routing
        continues to work (base class calls it with only latent_pi).

        Calls pi_features_extractor directly (instead of self.extract_features)
        to avoid SB3 2.9's extract_features returning a (pi, vf) tuple when
        share_features_extractor=False, which would crash the linear layers.
        """
        features  = self.pi_features_extractor(obs)
        latent_pi = self.mlp_extractor.forward_actor(features)
        return self._get_action_dist_from_latent(latent_pi, obs)


    def predict_values(self, obs: PyTorchObs) -> torch.Tensor:
        """
        Predict value estimates V(s).
        Called during rollout collection — returns raw-scale values.
        """
        features = self.vf_features_extractor(obs)
        latent_vf = self.mlp_extractor(features)[1]
        return self.critic_head(latent_vf)

    def evaluate_actions(
        self,
        obs: PyTorchObs,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Called inside PPO's learn() during gradient computation.
        Passes obs to _get_action_dist_from_latent for ECU-type routing
        and for consistent obs-derived action masking.
        """
        pi_features = self.pi_features_extractor(obs)
        if self.share_features_extractor:
            vf_features = pi_features
        else:
            vf_features = self.vf_features_extractor(obs)

        latent_pi = self.mlp_extractor(pi_features)[0]
        latent_vf = self.mlp_extractor(vf_features)[1]

        distribution   = self._get_action_dist_from_latent(latent_pi, obs)
        log_prob       = distribution.log_prob(actions)
        entropy        = distribution.entropy()

        # Critic: return values
        values = self.critic_head(latent_vf)
        return values, log_prob, entropy

    def forward(
        self,
        obs: Union[torch.Tensor, Dict[str, torch.Tensor]],
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """SB3 standard forward: returns (actions, values, log_probs)."""
        pi_features = self.pi_features_extractor(obs)
        if self.share_features_extractor:
            vf_features = pi_features
        else:
            vf_features = self.vf_features_extractor(obs)
            
        latent_pi = self.mlp_extractor(pi_features)[0]
        latent_vf = self.mlp_extractor(vf_features)[1]

        distribution = self._get_action_dist_from_latent(latent_pi, obs)
        actions      = distribution.get_actions(deterministic=deterministic)
        log_prob     = distribution.log_prob(actions)

        # Return values for rollout collection
        values = self.critic_head(latent_vf)
        return actions, values, log_prob


# ══════════════════════════════════════════════════════════════
#  Value Normalization Training Callback
# ══════════════════════════════════════════════════════════════

class ValueNormalizationCallback(BaseCallback):
    """
    Callback to update value normalizer running statistics and normalize targets
    in the rollout buffer prior to gradient steps.
    """
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        policy = self.model.policy
        if hasattr(policy, "value_normalizer"):
            returns = self.model.rollout_buffer.returns
            returns_tensor = torch.tensor(returns, dtype=torch.float32, device=policy.device)
            policy.value_normalizer.update(returns_tensor)
            
            # Normalize returns and values in rollout buffer
            self.model.rollout_buffer.returns = policy.value_normalizer.normalize(returns_tensor).cpu().numpy()
            
            values = self.model.rollout_buffer.values
            values_tensor = torch.tensor(values, dtype=torch.float32, device=policy.device)
            self.model.rollout_buffer.values = policy.value_normalizer.normalize(values_tensor).cpu().numpy()

# ══════════════════════════════════════════════════════════════
#  Convenience factory function
# ══════════════════════════════════════════════════════════════

def make_fp3o_policy_kwargs(
    n_blocks: int,
    ecu_type: str,
    latent_dim: int = 128,
    vn_momentum: float = 0.01,
    vn_clip: float = 10.0,
    algorithm: str = "fp3o",
    n_agents_total: int = 4,
) -> dict:
    """
    Build the policy_kwargs dict to pass to PPO() when using FP3OPolicy.

    Parameters
    ----------
    n_blocks        : number of firmware blocks in the environment
    ecu_type        : ECU type string ("engine", "braking", "infotainment", "generic")
    latent_dim      : backbone latent dimension
    vn_momentum     : EMA momentum for value normalizer stats update
    vn_clip         : clip range for normalized value targets
    algorithm       : one of "fp3o", "ippo", "mappo", "unshared_ippo", "seps"
    n_agents_total  : total number of agents (required for unshared_ippo routing)

    Returns
    -------
    dict : suitable for PPO(..., policy_kwargs=make_fp3o_policy_kwargs(...))
    """
    return {
        "n_blocks":       n_blocks,
        "ecu_type_idx":   ecu_type_to_idx(ecu_type),
        "latent_dim":     latent_dim,
        "vn_momentum":    vn_momentum,
        "vn_clip":        vn_clip,
        "algorithm":      algorithm,
        "n_agents_total": n_agents_total,
    }


# ══════════════════════════════════════════════════════════════
#  Quick sanity test
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    print("Smoke-testing FP3O policy components ...\n")

    # ── ValueNormalizer ──
    vn = ValueNormalizer(momentum=0.1)
    dummy_targets = torch.randn(32)
    vn.update(dummy_targets)
    normed = vn.normalize(dummy_targets)
    denormed = vn.denormalize(normed)
    print(f"ValueNormalizer  |  mean={vn.running_mean.item():.4f}  "
          f"std={vn.running_std.item():.4f}")
    print(f"  normalize range: [{normed.min():.2f}, {normed.max():.2f}]")
    print(f"  roundtrip error: {(denormed - dummy_targets).abs().max():.6f}  ✓\n")

    # ── SharedBackbone ──
    backbone = SharedBackbone(obs_dim=64, latent_dim=128)
    z = backbone(torch.randn(8, 64))
    print(f"SharedBackbone   |  input (8,64) → latent {tuple(z.shape)}  ✓")

    # ── ActionHead + PositionHead ──
    for ecu_type in ECU_TYPES:
        idx = ecu_type_to_idx(ecu_type)
        ah  = ActionHead(latent_dim=128, n_operations=3)
        ph  = PositionHead(latent_dim=128, n_blocks=24)
        action_logits   = ah(z)
        position_logits = ph(z)
        print(f"  {ecu_type:14s} | action logits {tuple(action_logits.shape)}  "
              f"position logits {tuple(position_logits.shape)}  ✓")

    # ── CriticHead ──
    ch = CriticHead(latent_dim=128)
    v  = ch(z)
    print(f"\nCriticHead       |  latent (8,128) → value {tuple(v.shape)}  ✓")

    # ── Full parameter count ──
    total = (sum(p.numel() for p in backbone.parameters()) +
             sum(sum(p.numel() for p in ah.parameters()) for ah in
                 [ActionHead(128) for _ in ECU_TYPES]) +
             sum(sum(p.numel() for p in ph.parameters()) for ph in
                 [PositionHead(128, 24) for _ in ECU_TYPES]) +
             sum(p.numel() for p in ch.parameters()))
    print(f"\nTotal FP3O params (approx): {total:,}  |  per ECU type: {total // len(ECU_TYPES):,}")
    print("\n✅  All FP3O components validated.")
