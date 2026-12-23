"""Frozen geometry backbones. Imports of upstream CUDA libraries are lazy."""
import os
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F


def _load(module, variable, embedded):
    if embedded:
        return
    path = os.getenv(variable)
    if not path:
        raise ValueError(f"Set {variable} to pretrained weights before the first SFT stage")
    state = torch.load(path, weights_only=True, map_location="cpu")
    state = state.get("state_dict", state)
    for prefix in ("module.", "backbone."):
        if any(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    module.load_state_dict(state, strict=True)


def depth_model(variant, embedded=False):
    from depth_anything_v2.dpt import DepthAnythingV2
    variants = {
        "vits": (64, [48, 96, 192, 384]),
        "vitb": (128, [96, 192, 384, 768]),
        "vitl": (256, [256, 512, 1024, 1024]),
    }
    features, channels = variants[variant]
    model = DepthAnythingV2(encoder=variant, features=features, out_channels=channels)
    _load(model, "DEPTH_ANYTHING_WEIGHTS", embedded)
    return model.eval().requires_grad_(False)


@lru_cache(maxsize=1)
def _estimator():
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    return depth_model(os.getenv("DEPTH_ANYTHING_VARIANT", "vitl")).to(device)


@torch.no_grad()
def predict_depth(rgb):
    """Habitat provider and offline map generator, using identical relative depth units."""
    return _estimator().infer_image(rgb[:, :, ::-1].copy())


class DepthAnythingTokens(nn.Module):
    """Use the DA-V2 encoder on a replicated, range-normalized one-channel depth map."""
    def __init__(self, config):
        super().__init__()
        model = depth_model(config.depth_variant, getattr(config, "auxiliary_weights_file", None))
        self.encoder = model.pretrained
        self.layer = model.intermediate_layer_idx[config.depth_variant][-1]
        config.depth_hidden_size = self.encoder.embed_dim

    def forward(self, depth):
        if depth.ndim != 4 or depth.size(1) != 1 or not torch.isfinite(depth).all():
            raise ValueError("Expected finite B x 1 x H x W depth maps")
        values = F.interpolate(depth.float(), (392, 392), mode="bilinear", align_corners=False)
        values = values - values.amin((2, 3), keepdim=True)
        values = values / values.amax((2, 3), keepdim=True).clamp_min(1e-6)
        mean = values.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = values.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        image = ((values - mean) / std).to(next(self.encoder.parameters()).dtype)
        tokens = self.encoder.get_intermediate_layers(image, [self.layer])[0]
        return F.avg_pool2d(tokens.transpose(1, 2).reshape(len(depth), -1, 28, 28), 4).flatten(2).transpose(1, 2)


class PointTransformerV3Tokens(nn.Module):
    """Pointcept PT-v3m1 encoder, one serialized cloud per observation."""
    def __init__(self, config):
        super().__init__()
        from pointcept.models.point_transformer_v3.point_transformer_v3m1_base import PointTransformerV3
        options = dict(getattr(config, "ptv3_options", {}))
        options.update(enc_mode=True, shuffle_orders=False, enable_flash=False)
        options.setdefault("in_channels", 3)
        self.channels = options["in_channels"]
        if self.channels not in (3, 6, 9):
            raise ValueError("PTv3 expects XYZ with optional additional feature channels")
        self.encoder = PointTransformerV3(**options)
        for module in self.encoder.modules():
            if hasattr(module, "shuffle_orders"):
                module.shuffle_orders = False
        _load(self.encoder, "PTV3_WEIGHTS", getattr(config, "auxiliary_weights_file", None))
        config.point_hidden_size = options.get("enc_channels", [512])[-1]

    def _apply(self, fn, *args, **kwargs):
        # spconv kernels require fp32 when the outer VLA is bf16.
        def move(t):
            moved = fn(t)
            if t.is_floating_point():
                return t.to(device=moved.device, dtype=torch.float32)
            return moved
        return super()._apply(move, *args, **kwargs)

    def forward(self, clouds):
        if clouds.ndim != 3 or clouds.shape[-1] != 3 or not torch.isfinite(clouds).all():
            raise ValueError("Expected finite B x N x 3 point clouds")
        output = []
        for cloud in clouds.float():
            grid = ((cloud - cloud.amin(0)) / 0.02).floor().int()
            # One representative per voxel. Stable ties also make policy rescoring repeatable.
            voxels, inverse = torch.unique(grid, dim=0, return_inverse=True)
            first = inverse.new_full((len(voxels),), len(cloud))
            first.scatter_reduce_(0, inverse, torch.arange(len(cloud), device=cloud.device), reduce="amin")
            coord = cloud[first]
            if len(coord) < 2:
                raise ValueError("Point observation has fewer than two occupied voxels")
            features = F.pad(coord, (0, self.channels - 3))
            with torch.autocast(device_type=cloud.device.type, enabled=False):
                point = self.encoder(dict(coord=coord, grid_coord=voxels, feat=features,
                                          offset=first.new_tensor([len(coord)])))
            output.append(F.adaptive_avg_pool1d(point.feat.T.unsqueeze(0), 32)[0].T)
        return torch.stack(output).to(clouds.dtype)
