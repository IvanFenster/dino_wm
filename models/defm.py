# [ARPL-WM] Depth encoders for DINO-WM: DeFM alone, and DINOv2 (RGB) + DeFM (depth) per-patch concat. New for this fork.
#
# DeFM (Patel et al. 2026, github.com/leggedrobotics/defm) is a DINOv2-style ViT trained on metric depth.
# It is used frozen, exactly like DINOv2 in DINO-WM: the world model sees its 384-D patch tokens.
#
# How the depth gets here: VWorldModel.encode_obs passes obs[k] for every k in encoder.input_keys, so these
# encoders read obs["depth"] (meters, (N, 1, H, W)), which datasets/drone_dset.py returns with return_depth=True.
# RGB still goes through VWorldModel.encoder_transform (resize to 196 px when "dino" is in the name); depth is
# converted to DeFM's 3-channel format at full size first and resized to the same 196 px here, so both give
# 14 x 14 = 196 tokens, the number train.py builds the predictor for (img_size // 16 patches per side).
#
# Needs the DeFM repo on PYTHONPATH (slurm/env.sh adds $WM/src/defm, which setup/savio_setup.sh clones).
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.dino import DinoV2Encoder

# From defm/utils/utils.py (DEFM_MEAN, DEFM_STD, convert_to_3channel_metric / preprocess_depth_batch).
# Re-implemented in torch so the batch stays on the GPU; same formulas and constants.
DEFM_MEAN = (0.248880, 0.495620, 0.492858)
DEFM_STD = (0.139357, 0.271314, 0.297177)


def defm_preprocess(depth, size, max_depth_c1=100.0, max_depth_c2=9.0):
    """depth: (N, 1, H, W) meters -> (N, 3, size, size) normalized DeFM input.
    C1 = log1p(d) / log1p(100), C2 = clip(log1p(d) / log1p(9), 0, 1), C3 = per-image min-max of log1p(d).
    Bilinear resize after the conversion, as in DeFM's own preprocess_depth_batch."""
    d = torch.nan_to_num(depth.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, max_depth_c1)
    log_d = torch.log1p(d)
    c1 = log_d / math.log1p(max_depth_c1)
    c2 = (log_d / math.log1p(max_depth_c2)).clamp(0.0, 1.0)
    flat = log_d.flatten(1)
    lo = flat.min(1)[0].view(-1, 1, 1, 1)
    hi = flat.max(1)[0].view(-1, 1, 1, 1)
    span = hi - lo
    c3 = torch.where(span > 0, (log_d - lo) / torch.where(span > 0, span, torch.ones_like(span)), torch.zeros_like(log_d))
    x = torch.cat([c1, c2, c3], 1)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    mean = torch.tensor(DEFM_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(DEFM_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def load_defm(model_name, weights=None):
    from defm.model_factory import create_defm_model   # DeFM repo, see header
    if weights:
        return create_defm_model(model_name, pretrained=True, pretrained_path=weights)
    return create_defm_model(model_name, pretrained=True)   # Hugging Face download into $HF_HOME


class DeFMEncoder(nn.Module):
    """Frozen DeFM ViT on depth. Output (N, 196, 384) patch tokens, like DinoV2Encoder."""

    input_keys = ("depth",)

    def __init__(self, name="defm_vit_s14", weights=None, image_size=224, feature_scale=1.0):
        super().__init__()
        self.name = name                          # no "dino" in it: VWorldModel leaves RGB alone, which is unused
        self.base_model = load_defm(name, weights)
        self.patch_size = self.base_model.patch_size
        self.emb_dim = self.base_model.num_features
        self.latent_ndim = 2
        self.input_size = (image_size // 16) * self.patch_size    # 196 for img_size 224, same as DINOv2 in DINO-WM
        self.feature_scale = float(feature_scale)                  # 1.0 = DeFM's raw tokens

    def forward(self, depth):
        x = defm_preprocess(depth, self.input_size)
        emb = self.base_model.forward_features(x)["x_norm_patchtokens"]
        return emb * self.feature_scale if self.feature_scale != 1.0 else emb


class DinoDeFMEncoder(nn.Module):
    """DINOv2 on RGB and DeFM on depth, concatenated per patch: (N, 196, 384 + 384).
    depth_scale multiplies the DeFM half (fixed, not trained) so both halves have a similar spread and weigh about
    the same in the MSE loss; scripts/drone/feature_stats.py measures it (std DINOv2 / std DeFM).
    As in the depth pilot, nothing trainable sits between the frozen encoders and the prediction target."""

    input_keys = ("visual", "depth")

    def __init__(self, dino_name="dinov2_vits14", defm_name="defm_vit_s14", defm_weights=None,
                 image_size=224, depth_scale=1.0):
        super().__init__()
        self.name = f"dino_{defm_name}"         # contains "dino": VWorldModel resizes RGB to 196 px as for DINOv2
        self.rgb = DinoV2Encoder(dino_name, "x_norm_patchtokens")
        self.depth = DeFMEncoder(defm_name, defm_weights, image_size, feature_scale=depth_scale)
        assert self.rgb.patch_size == self.depth.patch_size, "both encoders must give the same patch grid"
        self.patch_size = self.rgb.patch_size
        self.emb_dim = self.rgb.emb_dim + self.depth.emb_dim
        self.latent_ndim = 2

    def forward(self, visual, depth):
        return torch.cat([self.rgb(visual), self.depth(depth)], dim=-1)
