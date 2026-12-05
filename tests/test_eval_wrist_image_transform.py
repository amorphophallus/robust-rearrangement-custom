import torch

from src.common.vision import (
    CENTER_CROP_224_SPATIAL_TRANSFORM,
    LEGACY_224_SPATIAL_TRANSFORM,
    FrontCameraTransform,
    WristCameraTransform,
)


def test_wrist_center_crop_keeps_rgb_and_depth_pixel_aligned_without_interpolation():
    rows = torch.arange(240, dtype=torch.float32)[:, None].expand(240, 320)
    cols = torch.arange(320, dtype=torch.float32)[None, :].expand(240, 320)
    depth = rows * 1000 + cols
    rgbd = torch.stack((depth, rows, cols, depth), dim=0).unsqueeze(0)

    transform = WristCameraTransform(
        mode="eval", spatial_transform=CENTER_CROP_224_SPATIAL_TRANSFORM
    )
    output = transform(rgbd)

    expected_depth = depth[8:232, 48:272]
    assert output.shape == (1, 4, 224, 224)
    torch.testing.assert_close(output[0, 0], expected_depth)
    torch.testing.assert_close(output[0, 3], expected_depth)


def test_wrist_center_crop_supports_rgb_input():
    image = torch.arange(3 * 240 * 320, dtype=torch.float32).reshape(
        1, 3, 240, 320
    )
    transform = WristCameraTransform(
        mode="eval", spatial_transform=CENTER_CROP_224_SPATIAL_TRANSFORM
    )
    output = transform(image)

    torch.testing.assert_close(output, image[:, :, 8:232, 48:272])


def test_wrist_legacy_resize_and_front_transform_are_unchanged():
    image = torch.zeros((2, 3, 240, 320), dtype=torch.float32)
    wrist = WristCameraTransform(
        mode="eval", spatial_transform=LEGACY_224_SPATIAL_TRANSFORM
    )
    front = FrontCameraTransform(
        mode="eval", spatial_transform=LEGACY_224_SPATIAL_TRANSFORM
    )

    assert wrist(image).shape == (2, 3, 224, 224)
    assert front(image).shape == (2, 3, 224, 224)
