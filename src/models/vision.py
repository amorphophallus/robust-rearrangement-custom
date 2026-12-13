import math
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
import timm

import torch
import torch.nn as nn
import torch.nn.functional as F

from ipdb import set_trace as bp
from src.models.module_attr_mixin import ModuleAttrMixin
from src.common.pytorch_util import replace_submodules
from src.models.vit import vit_base_patch16


# Function borrowed from
# https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/model/vision/model_getter.py
def get_resnet(model_name, weights=None, **kwargs):
    """
    model_name: resnet18, resnet18_rgbd and so on
    size: 18, 34, 50
    """
    is_rgbd = model_name.endswith("rgbd")
    if is_rgbd:
        model_name = model_name.split("_")[0]

    func = getattr(torchvision.models, model_name)
    resnet = func(weights=weights, **kwargs)

    if is_rgbd:
        original_conv = resnet.conv1
        rgbd_conv1 = torch.nn.Conv2d(
            4,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False,
        )
        rgbd_conv1.weight.data[:, :3, :, :] = original_conv.weight.data
        rgbd_conv1.weight.data[:, 3, :, :] = 0
        resnet.conv1 = rgbd_conv1

    resnet.encoding_dim = resnet.fc.in_features
    resnet.fc = torch.nn.Identity()
    return resnet


class VisionEncoder(ModuleAttrMixin):
    model: nn.Module

    def freeze(self):
        for param in self.model.parameters():
            param.requires_grad = False

        self.model.eval()

    normalize = torchvision.transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )


class SpatialSoftmaxEncoder(VisionEncoder):
    def __init__(
        self,
        freeze=True,
        device="cuda",
        use_groupnorm=True,
        num_kp=32,
        *args,
        **kwargs,
    ) -> None:
        super().__init__()

        from robomimic.models.obs_core import VisualCore

        self.input_shape = [3, 224, 224]

        self.model = VisualCore(
            input_shape=self.input_shape,
            backbone_class="ResNet18Conv",
            pool_class="SpatialSoftmax",
            pool_kwargs={"num_kp": num_kp},
            flatten=True,
            feature_dimension=None,
        )

        self.encoding_dim = self.model.output_shape(self.input_shape)[0]

        if use_groupnorm:
            self.model = replace_submodules(
                root_module=self.model,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(
                    num_groups=x.num_features // 16, num_channels=x.num_features
                ),
            )

        self.model = self.model.to(device)

        if freeze:
            self.freeze()

    # Expect input to be a batch of images of shape (batch_size, 3, 224, 224) in range [0, 255]
    def forward(self, x):
        # Normalize images
        x = x / 255.0
        x = self.normalize(x)
        x = self.model(x)
        return x


class ResnetEncoder(VisionEncoder):
    def __init__(
        self,
        model_name,
        freeze=True,
        device="cuda",
        use_groupnorm=True,
        pretrained=True,
        camera_name=None,
        *args,
        **kwargs,
    ) -> None:
        super().__init__()
        assert model_name in ["resnet18", "resnet34", "resnet50", "resnet18_rgbd", "resnet34_rgbd", "resnet50_rgbd"]
        assert not freeze or pretrained, "If not pretrained, then freeze must be False"
        print(f"Loading resnet, pretrained={pretrained}")

        self.is_rgbd = model_name.endswith("rgbd")
        weights = "IMAGENET1K_V1" if pretrained else None

        self.model = get_resnet(model_name=model_name, weights=weights)
        self.encoding_dim = self.model.encoding_dim

        if self.is_rgbd:
            camera_names = ("wrist", "front")
            if camera_name not in camera_names:
                raise ValueError(
                    "RGBD resnet requires camera_name in "
                    f"{camera_names}, got {camera_name}"
                )
            self.normalize_rgb = torchvision.transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            )
            # Invalid sentinels until populated from LMDB metadata or restored
            # from a checkpoint. They can never be used as a normalizer.
            self.register_buffer(
                "depth_mean",
                torch.full((1, 1, 1), float("nan"), dtype=torch.float64),
            )
            self.register_buffer(
                "depth_std",
                torch.full((1, 1, 1), float("nan"), dtype=torch.float64),
            )
            self.register_buffer(
                "depth_count",
                torch.tensor(0, dtype=torch.int64),
            )
            self.camera_name = camera_name
            self._depth_stats_initialized = False
        else:
            self.camera_name = None

        if use_groupnorm:
            self.model = replace_submodules(
                root_module=self.model,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(
                    num_groups=x.num_features // 16, num_channels=x.num_features
                ),
            )

        self.model = self.model.to(device)

        if freeze:
            self.freeze()

    def set_depth_normalizer_stats(self, stats):
        if not self.is_rgbd:
            raise RuntimeError("Depth statistics can only be set on an RGBD encoder.")

        count = int(stats["count"])
        mean = float(stats["mean"])
        std = float(stats["std"])
        if count <= 0 or not math.isfinite(mean):
            raise ValueError(
                f"Invalid depth stats for {self.camera_name}: count={count}, mean={mean}."
            )
        if not math.isfinite(std) or std <= 0:
            raise ValueError(
                f"Invalid depth std for {self.camera_name}: {std}."
            )

        self.depth_mean.fill_(mean)
        self.depth_std.fill_(std)
        self.depth_count.fill_(count)
        self._depth_stats_initialized = True

    def _require_depth_normalizer_stats(self):
        if self._depth_stats_initialized:
            return

        count = int(self.depth_count.detach().cpu().item())
        mean = float(self.depth_mean.detach().cpu().item())
        std = float(self.depth_std.detach().cpu().item())
        if count <= 0 or not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
            raise RuntimeError(
                f"RGBD depth normalizer statistics for {self.camera_name} are not "
                "initialized. Inject LMDB statistics or load a checkpoint that "
                "contains depth_mean/depth_std/depth_count buffers."
            )
        self._depth_stats_initialized = True

    def get_depth_normalizer_stats(self):
        if not self.is_rgbd:
            return None
        self._require_depth_normalizer_stats()
        count = int(self.depth_count.detach().cpu().item())
        std = float(self.depth_std.detach().cpu().item())
        return {
            "count": count,
            "mean": float(self.depth_mean.detach().cpu().item()),
            "std": std,
            "M2": std * std * count,
        }

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        if self.is_rgbd:
            buffer_names = ("depth_mean", "depth_std", "depth_count")
            present = [prefix + name in state_dict for name in buffer_names]
            if any(present) and not all(present):
                error_msgs.append(
                    f"Partially missing RGBD depth statistics under {prefix!r}; "
                    f"expected all of {buffer_names}."
                )
            elif not any(present):
                error_msgs.append(
                    "RGBD checkpoint is missing required dataset-backed depth "
                    f"normalizer buffers under {prefix!r}."
                )
            else:
                self._depth_stats_initialized = False

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    # ResNet's adaptive pooling accepts variable H/W. Inputs are RGB in [0, 1]
    # with shape (batch_size, 3, H, W), or RGB-D with four channels.
    def forward(self, x):
        if self.is_rgbd:
            self._require_depth_normalizer_stats()
            rgb = x[:, :3, :, :]
            depth = x[:, 3:, :, :]
            rgb = self.normalize_rgb(rgb)
            depth_mean = self.depth_mean.to(device=depth.device, dtype=depth.dtype)
            depth_std = self.depth_std.to(device=depth.device, dtype=depth.dtype)
            depth = (depth - depth_mean) / depth_std
            x = torch.cat([rgb, depth], dim=1)
        else:
            x = self.normalize(x)

        x = self.model(x)
        return x


EMBODIED_MAE_SIZES = ("small", "base", "large")


def _parse_embodiedmae_model_name(model_name: str):
    """Parse an EmbodiedMAE model identifier into ``(size, default_is_rgbd)``."""
    name = str(model_name).strip().lower()
    is_rgbd = name.endswith("_rgbd")
    base_name = name[: -len("_rgbd")] if is_rgbd else name
    if base_name == "embodiedmae":
        return "base", is_rgbd
    if base_name.startswith("embodiedmae_"):
        size = base_name[len("embodiedmae_") :]
        if size in EMBODIED_MAE_SIZES:
            return size, is_rgbd
    raise ValueError(
        f"Unsupported EmbodiedMAE model_name={model_name!r}; expected one of "
        "embodiedmae[_{small,base,large}][_rgbd]."
    )


class TokenAttentionPool1d(nn.Module):
    """Pool a variable-length token sequence ``(B, N, D)`` into ``(B, D)``."""

    def __init__(self, embed_dim: int, num_heads: int = 8):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}."
            )
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, batch_first=True
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        query = self.query.expand(tokens.shape[0], -1, -1).to(
            device=tokens.device, dtype=tokens.dtype
        )
        pooled, _ = self.attn(query, tokens, tokens, need_weights=False)
        return self.norm(pooled.squeeze(1))


class EmbodiedMAEEncoder(VisionEncoder):
    """EmbodiedMAE vision encoder supporting RGB and RGB-D observations.

    Input contract is unified with ``ResnetEncoder`` / ``Actor``:
      - RGB channels ``x[:, :3]`` arrive in ``[0, 1]`` (already divided by 255 in ``Actor``)
        and are mapped to EmbodiedMAE's native ``[-1, 1]`` range.
      - Depth channel ``x[:, 3:4]`` (when RGB-D) arrives in metric meters and is converted to
        EmbodiedMAE's native ``[depth_min, depth_max]`` positive-meter range (default ``[0, 2]``),
        or dataset-backed z-score when ``depth_normalization="zscore"``.
    """

    def __init__(
        self,
        model_name="embodiedmae_base",
        freeze=True,
        device="cuda",
        pretrained=True,
        pretrained_model_name_or_path=None,
        input_modality=None,
        feature_aggregation="mean",
        num_attention_heads=8,
        depth_normalization="metric",
        depth_min=0.0,
        depth_max=2.0,
        camera_name=None,
        *args,
        **kwargs,
    ) -> None:
        super().__init__()
        from src.models.embodied_mae import (
            EmbodiedMAEModel,
            get_embodied_mae_preset_config,
        )

        size, default_is_rgbd = _parse_embodiedmae_model_name(model_name)
        assert not freeze or pretrained, "If not pretrained, then freeze must be False"

        if input_modality is None:
            self.is_rgbd = default_is_rgbd
        else:
            modality = str(input_modality).strip().lower()
            if modality not in ("rgb", "rgbd"):
                raise ValueError(
                    f"Unsupported input_modality={input_modality!r}; expected 'rgb' or 'rgbd'."
                )
            self.is_rgbd = modality == "rgbd"
        self.input_modality = "rgbd" if self.is_rgbd else "rgb"

        if feature_aggregation not in ("mean", "max", "modality_mean", "attention"):
            raise ValueError(
                f"Unsupported feature_aggregation={feature_aggregation!r}; "
                "expected one of ('mean', 'max', 'modality_mean', 'attention')."
            )
        self.feature_aggregation = feature_aggregation

        if depth_normalization not in ("metric", "zscore"):
            raise ValueError(
                f"Unsupported depth_normalization={depth_normalization!r}; "
                "expected 'metric' or 'zscore'."
            )
        self.depth_normalization = depth_normalization
        self.depth_min = float(depth_min)
        self.depth_max = float(depth_max)
        if self.depth_min < 0.0 or self.depth_max <= self.depth_min:
            raise ValueError(
                f"Invalid metric depth bounds: depth_min={self.depth_min}, depth_max={self.depth_max}."
            )

        self.model_size = size
        self._freeze = bool(freeze)
        self._track_depth_stats = bool(self.is_rgbd or camera_name is not None)
        if self._track_depth_stats:
            camera_names = ("wrist", "front")
            if camera_name is not None and camera_name not in camera_names:
                raise ValueError(
                    f"EmbodiedMAEEncoder requires camera_name in {camera_names}, got {camera_name}"
                )
            self.register_buffer(
                "depth_mean",
                torch.full((1, 1, 1), float("nan"), dtype=torch.float64),
            )
            self.register_buffer(
                "depth_std",
                torch.full((1, 1, 1), float("nan"), dtype=torch.float64),
            )
            self.register_buffer(
                "depth_count",
                torch.tensor(0, dtype=torch.int64),
            )
            self.camera_name = camera_name
            self._depth_stats_initialized = False
        else:
            self.camera_name = None

        if pretrained:
            repo_or_path = pretrained_model_name_or_path or f"ZibinDong/embodiedmae-{size}"
            print(
                f"Loading EmbodiedMAE ({self.input_modality}), pretrained={repo_or_path}"
            )
            try:
                self.model = EmbodiedMAEModel.from_pretrained(
                    repo_or_path,
                    enable_point_cloud=False,
                )
            except OSError:
                self.model = EmbodiedMAEModel.from_pretrained(
                    repo_or_path,
                    enable_point_cloud=False,
                    local_files_only=True,
                )
        else:
            print(
                f"Initializing EmbodiedMAE ({self.input_modality}), size={size}, pretrained=False"
            )
            config = get_embodied_mae_preset_config(size, enable_point_cloud=False)
            self.model = EmbodiedMAEModel(config)

        # Keep unused modality embedding modules frozen so DDP never sees unused gradients.
        for param in self.model.pc_embeddings.parameters():
            param.requires_grad = False
        if not self.is_rgbd:
            for param in self.model.depth_embeddings.parameters():
                param.requires_grad = False

        hidden_size = int(self.model.config.hidden_size)
        self.token_dim = hidden_size
        if self.feature_aggregation == "modality_mean" and self.is_rgbd:
            self.encoding_dim = 2 * hidden_size
        else:
            self.encoding_dim = hidden_size

        if self.feature_aggregation == "attention":
            self.attention_pool = TokenAttentionPool1d(
                embed_dim=hidden_size, num_heads=int(num_attention_heads)
            ).to(device)
        else:
            self.attention_pool = None

        self.model = self.model.to(device)
        if self._freeze:
            self.freeze()

    def train(self, mode: bool = True):
        super().train(mode)
        if self._freeze:
            self.model.eval()
        return self

    def set_depth_normalizer_stats(self, stats):
        if not self._track_depth_stats:
            raise RuntimeError("Depth statistics can only be set on an RGBD encoder.")

        count = int(stats["count"])
        mean = float(stats["mean"])
        std = float(stats["std"])
        if count <= 0 or not math.isfinite(mean):
            raise ValueError(
                f"Invalid depth stats for {self.camera_name}: count={count}, mean={mean}."
            )
        if not math.isfinite(std) or std <= 0:
            raise ValueError(
                f"Invalid depth std for {self.camera_name}: {std}."
            )

        self.depth_mean.fill_(mean)
        self.depth_std.fill_(std)
        self.depth_count.fill_(count)
        self._depth_stats_initialized = True

    def _has_valid_depth_stats(self) -> bool:
        if not self._track_depth_stats:
            return False
        if self._depth_stats_initialized:
            return True
        count = int(self.depth_count.detach().cpu().item())
        mean = float(self.depth_mean.detach().cpu().item())
        std = float(self.depth_std.detach().cpu().item())
        if count > 0 and math.isfinite(mean) and math.isfinite(std) and std > 0:
            self._depth_stats_initialized = True
            return True
        return False

    def _require_depth_normalizer_stats(self):
        if self._has_valid_depth_stats():
            return
        raise RuntimeError(
            f"RGBD depth normalizer statistics for {self.camera_name} are not "
            "initialized. Inject LMDB statistics or load a checkpoint that "
            "contains depth_mean/depth_std/depth_count buffers."
        )

    def get_depth_normalizer_stats(self):
        if not self._track_depth_stats:
            return None
        if self.depth_normalization == "zscore":
            self._require_depth_normalizer_stats()
        elif not self._has_valid_depth_stats():
            return None
        count = int(self.depth_count.detach().cpu().item())
        std = float(self.depth_std.detach().cpu().item())
        return {
            "count": count,
            "mean": float(self.depth_mean.detach().cpu().item()),
            "std": std,
            "M2": std * std * count,
        }

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        if self._track_depth_stats:
            buffer_names = ("depth_mean", "depth_std", "depth_count")
            present = [prefix + name in state_dict for name in buffer_names]
            if any(present) and not all(present):
                error_msgs.append(
                    f"Partially missing RGBD depth statistics under {prefix!r}; "
                    f"expected all of {buffer_names}."
                )
            elif not any(present) and self.depth_normalization == "zscore":
                error_msgs.append(
                    "RGBD checkpoint is missing required dataset-backed depth "
                    f"normalizer buffers under {prefix!r}."
                )
            elif all(present):
                self._depth_stats_initialized = False

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _prepare_inputs(self, x: torch.Tensor):
        if x.ndim != 4:
            raise ValueError(
                f"EmbodiedMAEEncoder expects 4D NCHW input, got shape {tuple(x.shape)}."
            )
        channels = x.shape[1]
        if self.is_rgbd:
            if channels != 4:
                raise ValueError(
                    "EmbodiedMAEEncoder configured for RGBD expects 4-channel input "
                    f"(RGB+D), got {channels} channels."
                )
        elif channels not in (3, 4):
            raise ValueError(
                "EmbodiedMAEEncoder configured for RGB expects 3-channel (or 4-channel RGBD) "
                f"input, got {channels} channels."
            )

        # Actor provides RGB in [0, 1]; EmbodiedMAE expects [-1, 1].
        rgb = x[:, :3, :, :].clamp(0.0, 1.0) * 2.0 - 1.0

        depth = None
        if self.is_rgbd:
            depth = x[:, 3:4, :, :]
            if self.depth_normalization == "metric":
                depth = torch.nan_to_num(
                    depth,
                    nan=self.depth_min,
                    posinf=self.depth_max,
                    neginf=-self.depth_max,
                )
                depth = depth.abs().clamp(self.depth_min, self.depth_max)
            else:
                self._require_depth_normalizer_stats()
                depth_mean = self.depth_mean.to(device=depth.device, dtype=depth.dtype)
                depth_std = self.depth_std.to(device=depth.device, dtype=depth.dtype)
                depth = (depth - depth_mean) / depth_std

        return rgb, depth

    def _aggregate_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.feature_aggregation == "mean":
            return tokens.mean(dim=1)
        if self.feature_aggregation == "max":
            return tokens.max(dim=1).values
        if self.feature_aggregation == "modality_mean":
            if self.is_rgbd:
                half = tokens.shape[1] // 2
                rgb_feat = tokens[:, :half].mean(dim=1)
                depth_feat = tokens[:, half:].mean(dim=1)
                return torch.cat([rgb_feat, depth_feat], dim=-1)
            return tokens.mean(dim=1)
        if self.feature_aggregation == "attention":
            return self.attention_pool(tokens)
        raise ValueError(f"Unsupported feature_aggregation={self.feature_aggregation!r}.")

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return dense encoded patch tokens ``(B, N_tokens, hidden_size)``."""
        rgb, depth = self._prepare_inputs(x)
        if self._freeze:
            with torch.no_grad():
                outputs = self.model(rgb, depth, None, add_mask=False)
        else:
            outputs = self.model(rgb, depth, None, add_mask=False)
        return outputs.last_hidden_states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_tokens(x)
        return self._aggregate_tokens(tokens)


class DinoV2Encoder(torch.nn.Module):
    def __init__(self, model_name="dinov2_vits14", freeze=True, device="cuda"):
        super().__init__()
        assert model_name in [
            "dinov2_vits14",
            "dinov2_vitb14",
            "dinov2_vitl14",
            "dinov2_vitg14",
        ]
        self.device = device

        # Model wants a batch of images of shape (batch_size, 3, 224, 224) and normalized
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)

        self.encoding_dim = self.model.norm.normalized_shape[0]

        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False

            self.model.eval()

        self.model = self.model.to(device)

        self.normalize = torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

    # Expect input to be a batch of images of shape (batch_size, 3, 224, 224) in range [0, 255]
    def forward(self, x):
        # Normalize images
        x = x / 255.0
        x = self.normalize(x)
        x = self.model(x)
        return x


class ClipViTEncoder(torch.nn.Module):
    def __init__(self, model_name="vit_clip", freeze=True, device="cuda"):
        super().__init__()
        self.device = device

        import timm
        from timm.models.vision_transformer import VisionTransformer

        # Model wants a batch of images of shape (batch_size, 3, 224, 224) and normalized
        self.model: VisionTransformer = timm.create_model(
            model_name="vit_base_patch16_clip_224.openai",
            pretrained=True,
            global_pool="token",
            num_classes=0,
        )

        self.encoding_dim = self.model.embed_dim

        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False

            self.model.eval()

        self.model = self.model.to(device)

        data_cfg = timm.data.resolve_data_config(self.model.pretrained_cfg)
        self.normalize = timm.data.create_transform(**data_cfg).transforms[-1]

    # Expect input to be a batch of images of shape (batch_size, 3, 224, 224) in range [0, 255]
    def forward(self, x):
        # Normalize images
        x = x / 255.0
        x = self.normalize(x)
        x = self.model(x)
        return x


class VIPEncoder(torch.nn.Module):
    def __init__(self, freeze=True, device="cuda", *args, **kwargs) -> None:
        super().__init__()

        from vip import load_vip

        self.device = device
        self.model = load_vip().module.to(device)
        self.encoding_dim = self.model.convnet.fc.out_features

        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False

            self.model.eval()

    # Expect input to be a batch of images of shape (batch_size, 3, 224, 224) in range [0, 255]
    def forward(self, x):
        x = self.model(x)
        return x


class R3MEncoder(torch.nn.Module):
    def __init__(
        self, model_name="r3m_18", freeze=True, device="cuda", *args, **kwargs
    ) -> None:
        super().__init__()
        from r3m import load_r3m

        assert model_name in ("r3m_18", "r3m_34", "r3m_50")

        model_name = f"resnet{model_name.split('_')[1]}"

        self.device = device
        self.model = load_r3m(modelid=model_name).module.to(device)
        self.encoding_dim = dict(
            resnet18=512,
            resnet34=512,
            resnet50=2048,
        )[model_name]

        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False

            self.model.eval()

    # Expect input to be a batch of images of shape (batch_size, 3, 224, 224) in range [0, 255]
    def forward(self, x):
        x = self.model(x)
        return x


class DinoEncoder(torch.nn.Module):
    def __init__(self, freeze=True, device="cuda", *args, **kwargs) -> None:
        super().__init__()
        self.device = device

        # Model wants a batch of images of shape (batch_size, 3, 224, 224) and normalized
        self.model = torch.hub.load("facebookresearch/dino:main", "dino_vits16")

        self.encoding_dim = self.model.norm.normalized_shape[0]

        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False

            self.model.eval()

        self.model = self.model.to(device)

        self.normalize = torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

    # Expect input to be a batch of images of shape (batch_size, 3, 224, 224) in range [0, 255]
    def forward(self, x):
        # Normalize images
        x = x / 255.0
        x = self.normalize(x)
        x = self.model(x)
        return x


class MAEEncoder(torch.nn.Module):
    def __init__(self, freeze=True, device="cuda", *args, **kwargs) -> None:
        super().__init__()
        self.device = device

        # Get the home folder
        # Weights downloaded from: https://github.com/facebookresearch/mae?tab=readme-ov-file#fine-tuning-with-pre-trained-checkpoints
        wts = Path("~").expanduser() / ".mae" / "mae_pretrain_vit_base.pth"

        # Model wants a batch of images of shape (batch_size, 3, 224, 224) and normalized
        vit = vit_base_patch16()
        state_dict = torch.load(wts, map_location=device)
        vit.load_state_dict(state_dict["model"], strict=False)

        self.model = vit

        self.encoding_dim = 768

        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False

            self.model.eval()

        self.normalize = torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

        self.model = self.model.to(device)

    # Expect input to be a batch of images of shape (batch_size, 3, 224, 224) in range [0, 255]
    def forward(self, x):
        # Normalize images
        x = x / 255.0
        x = self.normalize(x)
        x = self.model.forward_features(x)
        return x


class VoltronEncoder(torch.nn.Module):
    def __init__(self, freeze=True, device="cuda", *args, **kwargs) -> None:
        super().__init__()

        from voltron import instantiate_extractor, load as load_voltron

        # Load a frozen Voltron (V-Cond) model & configure a vector extractor
        vcond, preprocess = load_voltron(
            "v-cond",
            device=device,
            freeze=freeze,
            # cache="/data/scratch/ankile/.voltron",
        )
        vector_extractor = instantiate_extractor(vcond)().to(device)

        self.model = vcond
        self.preprocess = preprocess
        self.vector_extractor = vector_extractor

        self.encoding_dim = 384

    # Expect input to be a batch of images of shape (batch_size, 3, 224, 224) in range [0, 255]
    def forward(self, x, lang=None):
        x = self.preprocess(x)
        if lang is not None:
            x = self.model(x, lang, mode="multimodal")
        else:
            x = self.model(x, mode="visual")

        x = self.vector_extractor(x)
        return x


import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class AttentionPool2d(nn.Module):
    def __init__(
        self, spatial_dim: int, embed_dim: int, num_heads: int, output_dim: int = None
    ):
        super().__init__()
        self.positional_embedding = nn.Parameter(
            torch.randn(spatial_dim**2 + 1, embed_dim) / embed_dim**0.5
        )
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x: torch.Tensor):
        bp()
        x = x.flatten(start_dim=2).permute(2, 0, 1)  # NCHW -> (HW)NC
        x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW+1)NC
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (HW+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x[:1],
            key=x,
            value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat(
                [self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]
            ),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False,
        )
        return x.squeeze(0)


class DualInputAttentionPool2d(nn.Module):
    def __init__(
        self, spatial_dim: int, embed_dim: int, num_heads: int, output_dim: int = None
    ):
        super().__init__()
        self.positional_embedding = nn.Parameter(
            torch.randn(2 * spatial_dim**2 + 1, embed_dim) / embed_dim**0.5
        )
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        # x1, x2 shape: (batch_size, embed_dim, spatial_dim, spatial_dim)

        # Reshape and concatenate inputs
        x1 = x1.flatten(start_dim=2).permute(2, 0, 1)  # (HW)NC
        x2 = x2.flatten(start_dim=2).permute(2, 0, 1)  # (HW)NC
        x = torch.cat([x1, x2], dim=0)  # (2*HW)NC

        # Add global token
        global_token = x.mean(dim=0, keepdim=True)  # 1NC
        x = torch.cat([global_token, x], dim=0)  # (2*HW+1)NC

        # Add positional embeddings
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (2*HW+1)NC

        # Apply multi-head attention
        x, _ = F.multi_head_attention_forward(
            query=x[:1],
            key=x,
            value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat(
                [self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]
            ),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False,
        )
        return x.squeeze(0)


class DualInputProprioceptionAttentionPool2d(nn.Module):
    def __init__(
        self,
        spatial_dim: int,
        embed_dim: int,
        num_heads: int,
        prop_dim: int,
        output_dim: int = None,
    ):
        super().__init__()
        self.positional_embedding = nn.Parameter(
            torch.randn(2 * spatial_dim**2 + 2, embed_dim) / embed_dim**0.5
        )
        self.prop_projection = nn.Linear(prop_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, prop: torch.Tensor):
        # x1, x2 shape: (batch_size, embed_dim, spatial_dim, spatial_dim)
        # prop shape: (batch_size, prop_dim)

        # Reshape and concatenate visual inputs
        x1 = x1.flatten(start_dim=2).permute(2, 0, 1)  # (HW)NC
        x2 = x2.flatten(start_dim=2).permute(2, 0, 1)  # (HW)NC
        x = torch.cat([x1, x2], dim=0)  # (2*HW)NC

        # Project proprioception to embed_dim
        prop_embedded = self.prop_projection(prop).unsqueeze(0)  # 1NC

        # Add global token
        global_token = x.mean(dim=0, keepdim=True)  # 1NC

        # Concatenate global token, proprioception, and visual features
        x = torch.cat([global_token, prop_embedded, x], dim=0)  # (2*HW+2)NC

        # Add positional embeddings
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (2*HW+2)NC

        # Apply multi-head attention
        x, _ = F.multi_head_attention_forward(
            query=x[:2],  # Use global token and proprioception as queries
            key=x,
            value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat(
                [self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]
            ),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False,
        )
        return x.squeeze(0)


if __name__ == "__main__":
    # Usage example
    spatial_dim = 7  # for 7x7 feature maps
    embed_dim = 512  # assuming 512-dimensional features from ResNet
    num_heads = 8
    output_dim = 256

    pool = DualInputAttentionPool2d(spatial_dim, embed_dim, num_heads, output_dim)
    resnet_output1 = torch.randn(
        32, embed_dim, spatial_dim, spatial_dim
    )  # Batch size of 32
    resnet_output2 = torch.randn(32, embed_dim, spatial_dim, spatial_dim)
    aggregated_features = pool(resnet_output1, resnet_output2)
    print(aggregated_features.shape)  # Should output: torch.Size([32, 128])


class TimmEncoder(nn.Module):
    """
    Creates a vision encoder with the timm library.

    It uses the forward features of the model to get the encoding.
    """

    def __init__(
        self,
        model_name,
        freeze=True,
        device="cuda",
        feature_aggregation="mean",
        num_attention_heads=8,
        embedding_dim=None,
        *args,
        **kwargs,
    ) -> None:
        super().__init__()
        self.device = device
        self.feature_aggregation = feature_aggregation

        self.model = timm.create_model(model_name, pretrained=True, features_only=True)
        self.num_features = self.model.feature_info[-1]["num_chs"]

        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
            self.model.eval()

        self.model = self.model.to(device)

        data_cfg = timm.data.resolve_data_config(self.model.default_cfg)
        self.normalize = timm.data.create_transform(**data_cfg).transforms[-1]

        # Calculate spatial dimensions of the last feature map
        input_size = data_cfg["input_size"][1]  # Assuming square input
        total_stride = self.model.feature_info[-1]["reduction"]
        self.spatial_dim = input_size // total_stride

        # Define embedding_dim based on feature_aggregation method
        if embedding_dim is None:
            if feature_aggregation in ["mean", "max", "attention"]:
                self.embedding_dim = self.num_features
            elif feature_aggregation == "flatten":
                self.embedding_dim = (
                    self.num_features * self.spatial_dim * self.spatial_dim
                )
        else:
            self.embedding_dim = embedding_dim

        if feature_aggregation == "attention":
            self.attention_pool = AttentionPool2d(
                spacial_dim=self.spatial_dim,
                embed_dim=self.num_features,
                num_heads=num_attention_heads,
                output_dim=self.embedding_dim,
            )
        elif feature_aggregation in ["mean", "max"]:
            self.projection = nn.Linear(self.num_features, self.embedding_dim)
        elif feature_aggregation == "flatten":
            self.projection = nn.Linear(
                self.num_features * self.spatial_dim * self.spatial_dim,
                self.embedding_dim,
            )

    def aggregate_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.feature_aggregation == "mean":
            x = x.mean(dim=[2, 3])
            return self.projection(x) if hasattr(self, "projection") else x
        elif self.feature_aggregation == "max":
            x = x.max(dim=[2, 3])[0]
            return self.projection(x) if hasattr(self, "projection") else x
        elif self.feature_aggregation == "attention":
            return self.attention_pool(x)
        elif self.feature_aggregation == "flatten":
            x = x.flatten(start_dim=1)
            return self.projection(x) if hasattr(self, "projection") else x
        else:
            raise ValueError(f"Invalid feature aggregation: {self.feature_aggregation}")

    def forward(self, x):
        # Normalize images
        x = x / 255.0
        x = self.normalize(x)
        features = self.model(x)
        x = features[-1]  # Get the last feature map
        x = self.aggregate_features(x)
        return x
