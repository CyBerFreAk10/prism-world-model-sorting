"""Building / loading LeRobot's ACTPolicy, plus a hook to choose the CVAE latent z at inference.

LeRobot's ACT always feeds z = 0 at inference (the VAE encoder needs the expert's actions,
which we don't have at test time). Candidates are diversified by feeding other z values:
`LatentInjector` replaces the latent projection layer so that, when a z is set, it
projects that z instead of the zeros it receives. With no z set it is an exact no-op.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

IMG_KEY = "observation.images.overhead"
STATE_KEY = "observation.state"


def make_config(pcfg: dict, device="cuda"):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    return ACTConfig(
        chunk_size=pcfg["chunk_size"], n_action_steps=pcfg["n_action_steps"], kl_weight=pcfg["kl_weight"],
        latent_dim=pcfg["latent_dim"], dim_model=pcfg["dim_model"], n_encoder_layers=pcfg["n_encoder_layers"],
        n_decoder_layers=pcfg["n_decoder_layers"], dropout=pcfg["dropout"],
        vision_backbone=pcfg["vision_backbone"], pretrained_backbone_weights=pcfg["pretrained_backbone_weights"],
        input_features={IMG_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
                        STATE_KEY: PolicyFeature(type=FeatureType.STATE, shape=(6,))},
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        device=device)


class LatentInjector(nn.Module):
    def __init__(self, proj: nn.Linear):
        super().__init__()
        self.proj = proj
        self.z: torch.Tensor | None = None

    @property
    def weight(self):      # LeRobot reads `.weight.dtype` of this layer
        return self.proj.weight

    @property
    def bias(self):
        return self.proj.bias

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if self.z is None:
            return self.proj(latent)
        return self.proj(self.z.to(latent.dtype))


def install_injector(policy) -> LatentInjector:
    m = policy.model
    if not isinstance(m.encoder_latent_input_proj, LatentInjector):
        m.encoder_latent_input_proj = LatentInjector(m.encoder_latent_input_proj)
    return m.encoder_latent_input_proj


def load_policy(ckpt_dir, device="cuda"):
    """Returns (policy, stats, cfg). Weights are loaded read-only for inference."""
    from lerobot.policies.act.modeling_act import ACTPolicy
    ckpt_dir = Path(ckpt_dir)
    policy = ACTPolicy.from_pretrained(str(ckpt_dir / "policy"))
    policy.to(device).eval()
    stats = json.load(open(ckpt_dir / "stats.json"))
    cfg = json.load(open(ckpt_dir / "train_config.json"))
    install_injector(policy)
    return policy, stats, cfg
