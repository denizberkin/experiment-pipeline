from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_pipeline.components.models.base import ModelFactory
from eval_pipeline.registry import register_component


class _ConvBlock(nn.Sequential):
    """Identical to conditional_unet._ConvBlock, so child names and tensor names match."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(output_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(output_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )


class UnconditionalUNet(nn.Module):
    def __init__(
        self,
        input_channels: int = 1,
        output_channels: int = 1,
        base_channels: int = 64,
        max_channels: int = 512,
        levels: int = 4,
        residual_output: bool = False,
    ) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError("levels must be positive")
        if residual_output and input_channels != output_channels and output_channels != 1:
            raise ValueError(
                "residual_output predicts a correction to the source image, so "
                f"input_channels ({input_channels}) must equal output_channels "
                f"({output_channels}), or output a single channel that the residual is "
                "added to (multi-contrast input)"
            )
        self.input_channels = int(input_channels)
        channels = [min(base_channels * 2**level, max_channels) for level in range(levels)]
        bottleneck_channels = min(channels[-1] * 2, max_channels)

        self.encoders = nn.ModuleList()
        previous = input_channels
        for channel in channels:
            self.encoders.append(_ConvBlock(previous, channel))
            previous = channel
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _ConvBlock(channels[-1], bottleneck_channels)

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        previous = bottleneck_channels
        for channel in reversed(channels):
            self.upconvs.append(nn.ConvTranspose2d(previous, channel, 2, stride=2))
            self.decoders.append(_ConvBlock(channel * 2, channel))
            previous = channel

        if residual_output:
            self.residual_head = nn.Conv2d(channels[0], output_channels, 1)
            nn.init.zeros_(self.residual_head.weight)
            nn.init.zeros_(self.residual_head.bias)
            self.output = None
        else:
            self.residual_head = None
            self.output = nn.Sequential(nn.Conv2d(channels[0], output_channels, 1), nn.Tanh())

    def forward(
        self,
        image: torch.Tensor,
        target_domain: torch.Tensor | None = None,
        source_domain: torch.Tensor | None = None,
        slice_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # target_domain, source_domain and slice_pos are accepted so the trainer and the
        # submission script can call this exactly like ConditionalUNet, and are never read.
        del target_domain, source_domain, slice_pos
        skips = []
        x = image
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips), strict=True):
            x = upconv(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat((x, skip), dim=1))

        if self.residual_head is None:
            return self.output(x)
        # Same residual convention as ConditionalUNet: added in the bounded [-1, 1] range to the
        # contrast being predicted (channel 0 for multi-contrast input), zero-init head so
        # step 0 is the identity, clamped only outside training.
        base = image if image.shape[1] == self.residual_head.out_channels else image[:, :1]
        prediction = base + self.residual_head(x)
        return prediction if self.training else prediction.clamp(-1, 1)


def unconditional_unet_from_state_dict(state: dict[str, torch.Tensor]) -> UnconditionalUNet:
    """Rebuild the architecture a checkpoint was trained with from its tensors, then load it.

    Widths come from the first encoder conv and the bottleneck, the residual head from its key
    name; the load is strict, so a conditional checkpoint (embedding/FiLM/slice tensors) fails
    loudly instead of loading with its conditioning silently dropped.
    """
    levels = len({key.split(".")[1] for key in state if key.startswith("encoders.")})
    model = UnconditionalUNet(
        input_channels=int(state["encoders.0.0.weight"].shape[1]),
        base_channels=int(state["encoders.0.0.weight"].shape[0]),
        max_channels=int(state["bottleneck.0.weight"].shape[0]),
        levels=levels,
        residual_output="residual_head.weight" in state,
    )
    model.load_state_dict(state, strict=True)
    return model


@register_component("task3_unconditional_unet", category="model")
class UnconditionalUNetFactory(ModelFactory[UnconditionalUNet]):
    def build(self) -> UnconditionalUNet:
        # The conditional configs carry these keys; refusing them here means a config that
        # still asks for conditioning cannot silently train an unconditional model.
        for flag in ("film_conditioning", "slice_conditioning"):
            if bool(self.params.get(flag, False)):
                raise ValueError(
                    f"task3_unconditional_unet has no conditioning; set model.params.{flag} = false"
                )
        model = UnconditionalUNet(
            input_channels=int(self.params.get("input_channels", 1)),
            output_channels=int(self.params.get("output_channels", 1)),
            base_channels=int(self.params.get("base_channels", 64)),
            max_channels=int(self.params.get("max_channels", 512)),
            levels=int(self.params.get("levels", 4)),
            residual_output=bool(self.params.get("residual_output", False)),
        )
        checkpoint = self.params.get("checkpoint")
        device = self._device()
        if checkpoint:
            state = torch.load(checkpoint, map_location=device, weights_only=True)
            model.load_state_dict(state.get("model", state), strict=True)
        return model.to(device)

    def _device(self) -> torch.device:
        configured = self.params.get("device")
        if isinstance(configured, list):
            configured = configured[0]
        if isinstance(configured, int):
            configured = f"cuda:{configured}"
        device = torch.device(configured or "cpu")
        return torch.device("cpu") if device.type == "cuda" and not torch.cuda.is_available() else device
