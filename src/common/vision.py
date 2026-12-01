from typing import Optional, Tuple

import torch
import torch.nn as nn
import torchvision

# torchvision.disable_beta_transforms_warning()

from torchvision import transforms
import torchvision.transforms.functional as F

# from torchvision.transforms import v2 as transforms
from ipdb import set_trace as bp  # noqa


LEGACY_224_SPATIAL_TRANSFORM = "legacy-224"
CENTER_CROP_224_SPATIAL_TRANSFORM = "center-crop-224"
NO_SPATIAL_TRANSFORM = "none"
SUPPORTED_IMAGE_SPATIAL_TRANSFORMS = (
    LEGACY_224_SPATIAL_TRANSFORM,
    CENTER_CROP_224_SPATIAL_TRANSFORM,
    NO_SPATIAL_TRANSFORM,
)
NATIVE_RGBD_SIZE = (240, 320)


def _validate_spatial_transform(spatial_transform: str) -> None:
    if spatial_transform not in SUPPORTED_IMAGE_SPATIAL_TRANSFORMS:
        raise ValueError(
            "Unsupported image spatial transform "
            f"{spatial_transform!r}; expected one of "
            f"{SUPPORTED_IMAGE_SPATIAL_TRANSFORMS}."
        )


def _validate_native_size(x: torch.Tensor, camera_name: str) -> None:
    spatial_shape = tuple(x.shape[-2:])
    if spatial_shape != NATIVE_RGBD_SIZE:
        raise ValueError(
            f"{camera_name} camera spatial transform 'none' requires native "
            f"240x320 input, got {spatial_shape}."
        )


def transform_points_crop(
    points_2d: torch.Tensor,
    *,
    top: int,
    left: int,
) -> torch.Tensor:
    """Shift `(..., 2)` `[u, v]` pixel coordinates for a crop at `(top, left)`."""
    offset = points_2d.new_tensor([float(left), float(top)])
    return points_2d - offset


def transform_points_resize(
    points_2d: torch.Tensor,
    *,
    in_size: Tuple[int, int],
    out_size: Tuple[int, int],
) -> torch.Tensor:
    """Scale `(..., 2)` `[u, v]` pixel coordinates for a resize `(in_h, in_w) -> (out_h, out_w)`.

    Uses PyTorch's ``align_corners=False`` pixel-center convention so that a
    pixel center at ``(u + 0.5, v + 0.5)`` maps to ``((u + 0.5) * sx - 0.5, ...)``.
    """
    in_h, in_w = int(in_size[0]), int(in_size[1])
    out_h, out_w = int(out_size[0]), int(out_size[1])
    if in_h == out_h and in_w == out_w:
        return points_2d
    scale = points_2d.new_tensor([out_w / max(in_w, 1), out_h / max(in_h, 1)])
    return (points_2d + 0.5) * scale - 0.5


def transform_points_resized_crop(
    points_2d: torch.Tensor,
    *,
    top: int,
    left: int,
    crop_height: int,
    crop_width: int,
    out_size: Tuple[int, int],
) -> torch.Tensor:
    """Transform `(..., 2)` `[u, v]` coordinates through crop followed by resize."""
    cropped = transform_points_crop(points_2d, top=top, left=left)
    return transform_points_resize(
        cropped,
        in_size=(crop_height, crop_width),
        out_size=out_size,
    )


def transform_points_hflip(points_2d: torch.Tensor, *, width: int) -> torch.Tensor:
    """Mirror `(..., 2)` `[u, v]` coordinates horizontally for an image of `width`."""
    flipped = points_2d.clone()
    flipped[..., 0] = float(width - 1) - flipped[..., 0]
    return flipped


def transform_points_vflip(points_2d: torch.Tensor, *, height: int) -> torch.Tensor:
    """Mirror `(..., 2)` `[u, v]` coordinates vertically for an image of `height`."""
    flipped = points_2d.clone()
    flipped[..., 1] = float(height - 1) - flipped[..., 1]
    return flipped


def _center_crop_with_points(
    x: torch.Tensor,
    output_size: Tuple[int, int],
    points_2d: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    in_h, in_w = int(x.shape[-2]), int(x.shape[-1])
    out_h, out_w = int(output_size[0]), int(output_size[1])
    if in_h == out_h and in_w == out_w:
        return x, points_2d

    if in_h >= out_h and in_w >= out_w:
        top = int(round((in_h - out_h) / 2.0))
        left = int(round((in_w - out_w) / 2.0))
        x = F.crop(x, top, left, out_h, out_w)
    else:
        pad_top = max((out_h - in_h) // 2, 0)
        pad_left = max((out_w - in_w) // 2, 0)
        top = int(round((in_h - out_h) / 2.0)) if in_h >= out_h else -pad_top
        left = int(round((in_w - out_w) / 2.0)) if in_w >= out_w else -pad_left
        x = F.center_crop(x, output_size)

    if points_2d is not None:
        points_2d = transform_points_crop(points_2d, top=top, left=left)
    return x, points_2d


class FrontCameraTransform(nn.Module):
    def __init__(
        self,
        mode="train",
        spatial_transform=LEGACY_224_SPATIAL_TRANSFORM,
    ):
        super().__init__()
        _validate_spatial_transform(spatial_transform)
        self.mode = mode
        self.spatial_transform = spatial_transform
        self.margin = 20
        self.crop_size = (224, 224)
        self.input_size = NATIVE_RGBD_SIZE

        self.rgb_augment = transforms.Compose([
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.3),
            transforms.GaussianBlur(kernel_size=5, sigma=(0.01, 2.0)),
        ])

    def forward_with_points(
        self,
        x: torch.Tensor,
        points_2d: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x shape: (N, C, H, W); points_2d shape: (N, 2) in [u, v] pixel coords.
        c = x.shape[1]

        if self.mode == "train":
            if c == 4:
                rgb, depth = x[:, :3, ...], x[:, 3:, ...]
                rgb = self.rgb_augment(rgb)
                x = torch.cat([rgb, depth], dim=1)
            else:
                x = self.rgb_augment(x)

            if self.spatial_transform == NO_SPATIAL_TRANSFORM:
                _validate_native_size(x, "Front")
                return x, points_2d

            # A canonical cross-simulator frame is already 224x224. Applying
            # the legacy 240x280 pre-crop would pad it before random cropping,
            # introducing artificial black borders.
            if tuple(x.shape[-2:]) != self.crop_size:
                if x.shape[-2] < self.crop_size[0] or x.shape[-1] < self.crop_size[1]:
                    raise ValueError(
                        "Front camera input is too small for a 224x224 crop: "
                        f"{tuple(x.shape[-2:])}"
                    )
                if (
                    x.shape[-2] >= self.input_size[0]
                    and x.shape[-1] >= self.input_size[1] - 2 * self.margin
                ):
                    # Preserve the historical augmentation for 240x320 inputs.
                    x, points_2d = _center_crop_with_points(
                        x,
                        (self.input_size[0], self.input_size[1] - 2 * self.margin),
                        points_2d,
                    )
                # RandomCrop.get_params uses one crop for the whole batch, so
                # RGB, depth, and 2D points stay geometrically synchronized.
                i, j, h, w = transforms.RandomCrop.get_params(
                    x, output_size=self.crop_size
                )
                x = F.crop(x, i, j, h, w)
                if points_2d is not None:
                    points_2d = transform_points_crop(points_2d, top=i, left=j)
        else:
            if self.spatial_transform == NO_SPATIAL_TRANSFORM:
                _validate_native_size(x, "Front")
                return x, points_2d
            x, points_2d = _center_crop_with_points(x, self.crop_size, points_2d)
        return x, points_2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_points(x, None)
        return out

    def train(self, mode=True):
        super().train(mode)
        self.mode = "train" if mode else "eval"

    def eval(self):
        super().eval()
        self.mode = "eval"


class WristCameraTransform(nn.Module):
    def __init__(
        self,
        mode="train",
        spatial_transform=LEGACY_224_SPATIAL_TRANSFORM,
    ):
        super().__init__()
        _validate_spatial_transform(spatial_transform)
        self.mode = mode
        self.spatial_transform = spatial_transform
        self.target_size = (224, 224)

        self.rgb_augment = transforms.Compose([
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.3),
            transforms.GaussianBlur(kernel_size=5, sigma=(0.01, 2.0)),
        ])

    def forward_with_points(
        self,
        x: torch.Tensor,
        points_2d: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        c = x.shape[1]
        in_size = (int(x.shape[-2]), int(x.shape[-1]))

        if c == 4:
            rgb, depth = x[:, :3, ...], x[:, 3:, ...]
            if self.mode == "train":
                rgb = self.rgb_augment(rgb)

            if self.spatial_transform == NO_SPATIAL_TRANSFORM:
                _validate_native_size(x, "Wrist")
                return torch.cat([rgb, depth], dim=1), points_2d

            if self.spatial_transform == CENTER_CROP_224_SPATIAL_TRANSFORM:
                rgb, points_2d = _center_crop_with_points(
                    rgb, self.target_size, points_2d
                )
                depth, _ = _center_crop_with_points(depth, self.target_size, None)
                return torch.cat([rgb, depth], dim=1), points_2d

            # 关键：必须分开 Resize 保持深度精度
            rgb = F.resize(
                rgb,
                self.target_size,
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            )
            depth = F.resize(
                depth,
                self.target_size,
                interpolation=transforms.InterpolationMode.NEAREST,
            )
            if points_2d is not None:
                points_2d = transform_points_resize(
                    points_2d, in_size=in_size, out_size=self.target_size
                )
            return torch.cat([rgb, depth], dim=1), points_2d
        else:
            if self.mode == "train":
                x = self.rgb_augment(x)
            if self.spatial_transform == NO_SPATIAL_TRANSFORM:
                _validate_native_size(x, "Wrist")
                return x, points_2d
            if self.spatial_transform == CENTER_CROP_224_SPATIAL_TRANSFORM:
                return _center_crop_with_points(x, self.target_size, points_2d)
            x = F.resize(
                x,
                self.target_size,
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            )
            if points_2d is not None:
                points_2d = transform_points_resize(
                    points_2d, in_size=in_size, out_size=self.target_size
                )
            return x, points_2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_points(x, None)
        return out

    def train(self, mode=True):
        super().train(mode)
        self.mode = "train" if mode else "eval"

    def eval(self):
        super().eval()
        self.mode = "eval"
