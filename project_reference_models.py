"""Original project reference architectures, MIT. Only used for same-device latency."""

"""Baseline MobileNetV2 architecture for hot-rolled steel defect classification."""


from typing import Callable

import torch
import torch.nn as nn

# Standard 7-stage MobileNetV2 block configuration: (expand_ratio, channels, num_blocks, stride).
INVERTED_RESIDUAL_SETTING: tuple[tuple[int, int, int, int], ...] = (
    (1, 16, 1, 1),
    (6, 24, 2, 2),
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 3, 2),
    (6, 320, 1, 1),
)


def _make_divisible(v: float, divisor: int = 8, min_value: int | None = None) -> int:
    """Round channel count to the nearest divisible integer without shrinking below 90%."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ConvBNReLU(nn.Sequential):
    """Standard Conv2d + BatchNorm2d + ReLU6 building block."""

    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_planes),
            # Avoid inplace=True so backward hooks (e.g., Grad-CAM) never hit view-modification errors.
            nn.ReLU6(inplace=False),
        )


class InvertedResidual(nn.Module):
    """MobileNetV2 Inverted Residual block with Linear Bottleneck projection."""

    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int,
        expand_ratio: int,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")

        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup
        hidden_dim = int(round(inp * expand_ratio))

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1))

        layers.extend(
            [
                ConvBNReLU(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=3,
                    stride=stride,
                    groups=hidden_dim,
                ),
                # Linear bottleneck: no non-linearity after 1x1 projection to preserve low-dim manifolds.
                nn.Conv2d(hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(oup),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


def init_kaiming_weights(module: nn.Module) -> None:
    """Apply uniform Kaiming He initialization for training from scratch."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.01)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class _BaseMobileNetV2(nn.Module):
    """Shared 7-stage MobileNetV2 backbone with configurable per-stage block builder."""

    def __init__(
        self,
        num_classes: int = 6,
        width_mult: float = 1.0,
        dropout: float = 0.2,
        block_builder: Callable[[int, int, int, int, int], nn.Module] | None = None,
    ) -> None:
        super().__init__()
        input_channel = _make_divisible(32 * width_mult, 8)
        self.last_channel = _make_divisible(1280 * max(1.0, width_mult), 8)

        self.stem = ConvBNReLU(3, input_channel, kernel_size=3, stride=2)

        stages: list[nn.Module] = []
        for stage_idx, (t, c, n, s) in enumerate(INVERTED_RESIDUAL_SETTING, start=1):
            output_channel = _make_divisible(c * width_mult, 8)
            stage_blocks: list[nn.Module] = []
            for block_idx in range(n):
                stride = s if block_idx == 0 else 1
                if block_builder is not None:
                    block = block_builder(stage_idx, input_channel, output_channel, stride, t)
                else:
                    block = InvertedResidual(input_channel, output_channel, stride, expand_ratio=t)
                stage_blocks.append(block)
                input_channel = output_channel
            stages.append(nn.Sequential(*stage_blocks))

        self.stages = nn.Sequential(*stages)
        self.conv_head = ConvBNReLU(input_channel, self.last_channel, kernel_size=1, stride=1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.last_channel, num_classes),
        )

        init_kaiming_weights(self)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 1280-D pooled feature embeddings before the linear classifier."""
        x = self.stem(x)
        x = self.stages(x)
        x = self.conv_head(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.classifier(features)


class MobileNetV2Base(_BaseMobileNetV2):
    """Standard MobileNetV2 baseline trained from scratch (weights=None)."""

    def __init__(
        self,
        num_classes: int = 6,
        width_mult: float = 1.0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
            block_builder=None,
        )


"""CBAM-MobileNetV2 baseline integrating Channel and Spatial Attention in Stages 3-7."""


from typing import Iterable

import torch
import torch.nn as nn



class ChannelAttention(nn.Module):
    """CBAM Channel Attention using parallel AvgPool and MaxPool with shared 1x1 MLP."""

    def __init__(self, in_planes: int, reduction: int = 16) -> None:
        super().__init__()
        hidden_planes = max(1, in_planes // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, hidden_planes, kernel_size=1, bias=False),
            nn.ReLU(inplace=False),
            nn.Conv2d(hidden_planes, in_planes, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """CBAM Spatial Attention compressing channel mean/max followed by a 7x7 convolution."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(concat))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018)."""

    def __init__(
        self,
        in_planes: int,
        reduction: int = 16,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.ca = ChannelAttention(in_planes, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out


class CBAMMobileNetV2(_BaseMobileNetV2):
    """MobileNetV2 with CBAM attached after every InvertedResidual block in selected stages."""

    def __init__(
        self,
        num_classes: int = 6,
        width_mult: float = 1.0,
        dropout: float = 0.2,
        cbam_stages: Iterable[int] = (3, 4, 5, 6, 7),
    ) -> None:
        self.cbam_stages = tuple(int(s) for s in cbam_stages)
        cbam_stage_set = set(self.cbam_stages)

        def _build_block(
            stage_idx: int,
            inp: int,
            oup: int,
            stride: int,
            expand_ratio: int,
        ) -> nn.Module:
            block = InvertedResidual(inp, oup, stride, expand_ratio=expand_ratio)
            if stage_idx in cbam_stage_set:
                return nn.Sequential(block, CBAM(oup))
            return block

        super().__init__(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
            block_builder=_build_block,
        )


"""Coordinate Attention module (Hou et al., CVPR 2021)."""


import torch
import torch.nn as nn


class h_sigmoid(nn.Module):
    """Hard-sigmoid activation: ReLU6(x + 3) / 6."""

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + 3.0) / 6.0


class h_swish(nn.Module):
    """Hard-swish activation: x * h_sigmoid(x)."""

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sigmoid(x)


class CoordinateAttention(nn.Module):
    """Factorized 2D attention preserving directional X and Y coordinates."""

    def __init__(self, inp: int, oup: int, reduction: int = 32) -> None:
        super().__init__()
        if inp <= 0 or oup <= 0:
            raise ValueError(f"inp and oup must be positive, got inp={inp}, oup={oup}")
        if reduction <= 0:
            raise ValueError(f"reduction must be positive, got {reduction}")

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        _, _, h, w = x.size()

        # Pool vertically and horizontally into 1D coordinate descriptors.
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        return identity * a_w * a_h


"""CA-MS-MobileNetV2 architecture with Channel-Split Multi-Scale DWConv and Coordinate Attention."""


import torch
import torch.nn as nn



class CA_MS_InvertedResidual(nn.Module):
    """Inverted residual block with channel-split 3x3/5x5 DWConv and Coordinate Attention."""

    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int,
        expand_ratio: int = 6,
        use_multiscale: bool = True,
        use_ca: bool = True,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")

        self.stride = stride
        self.use_res_connect = stride == 1 and inp == oup
        self.hidden_dim = int(round(inp * expand_ratio))
        self.use_multiscale = bool(use_multiscale) and self.hidden_dim >= 2
        self.use_ca = bool(use_ca)

        self.expand: nn.Module = (
            ConvBNReLU(inp, self.hidden_dim, kernel_size=1)
            if expand_ratio != 1
            else nn.Identity()
        )

        if self.use_multiscale:
            self.c1 = self.hidden_dim // 2
            self.c2 = self.hidden_dim - self.c1
            self.dw3 = ConvBNReLU(
                self.c1,
                self.c1,
                kernel_size=3,
                stride=stride,
                groups=self.c1,
            )
            self.dw5 = ConvBNReLU(
                self.c2,
                self.c2,
                kernel_size=5,
                stride=stride,
                groups=self.c2,
            )
        else:
            self.dw = ConvBNReLU(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=3,
                stride=stride,
                groups=self.hidden_dim,
            )

        self.ca: nn.Module = (
            CoordinateAttention(self.hidden_dim, self.hidden_dim, reduction=32)
            if self.use_ca
            else nn.Identity()
        )

        # Linear bottleneck projection intentionally omits ReLU6 to avoid low-dim collapse.
        self.project = nn.Sequential(
            nn.Conv2d(self.hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.expand(x)
        if self.use_multiscale:
            if self.c1 == self.c2:
                x1, x2 = torch.chunk(feat, 2, dim=1)
            else:
                x1, x2 = torch.split(feat, [self.c1, self.c2], dim=1)
            out = torch.cat([self.dw3(x1), self.dw5(x2)], dim=1)
        else:
            out = self.dw(feat)

        out = self.ca(out)
        out = self.project(out)
        if self.use_res_connect:
            return x + out
        return out


class CAMSMobileNetV2(_BaseMobileNetV2):
    """7-stage MobileNetV2 backbone upgraded with CA_MS_InvertedResidual in selected stages."""

    def __init__(
        self,
        num_classes: int = 6,
        width_mult: float = 1.0,
        dropout: float = 0.2,
        ca_stages: tuple[int, ...] | list[int] = (4, 5, 6),
        use_multiscale: bool = True,
        use_ca: bool = True,
    ) -> None:
        stage_tuple = tuple(int(s) for s in ca_stages)
        num_stages = len(INVERTED_RESIDUAL_SETTING)
        for s in stage_tuple:
            if s < 1 or s > num_stages:
                raise ValueError(f"ca_stages entries must be in 1..{num_stages}, got {s}")
        self.ca_stages = stage_tuple
        self.use_multiscale = bool(use_multiscale)
        self.use_ca = bool(use_ca)

        ca_stage_set = set(self.ca_stages)

        def _build_block(
            stage_idx: int,
            inp: int,
            oup: int,
            stride: int,
            expand_ratio: int,
        ) -> nn.Module:
            if stage_idx in ca_stage_set:
                return CA_MS_InvertedResidual(
                    inp,
                    oup,
                    stride=stride,
                    expand_ratio=expand_ratio,
                    use_multiscale=self.use_multiscale,
                    use_ca=self.use_ca,
                )
            return InvertedResidual(inp, oup, stride=stride, expand_ratio=expand_ratio)

        super().__init__(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
            block_builder=_build_block,
        )



def build_reference_model(name,kwargs):
    common={k:kwargs[k] for k in ['num_classes','width_mult','dropout'] if k in kwargs}
    if name=='mobilenetv2': return MobileNetV2Base(**common)
    if name=='cbam_mobilenetv2': return CBAMMobileNetV2(**common)
    if name=='ca_ms_mobilenetv2':
        common.update({k:kwargs[k] for k in ['ca_stages','use_multiscale','use_ca'] if k in kwargs})
        return CAMSMobileNetV2(**common)
    raise ValueError(name)
