import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from collections import OrderedDict



class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, 
                 kernel_size: int = 3, stride: int = 1, padding: int = 1,
                 Block_name: str = "down"):
        """
        Down-sampling block: Conv-BN-ReLU × 2 → MaxPool2d.

        Args:
            in_ch      : input channels
            out_ch     : output channels
            kernel_size: conv kernel size  (default 3)
            stride     : conv stride       (default 1)
            padding    : conv padding      (default 1)
            Block_name : name prefix for each layer

        Formulas:
            Conv2d:      H_out = floor((H_in + 2·padding - kernel_size) / stride) + 1
            MaxPool2d(2): H_out = floor(H_in / 2)

        Size flow  (B, in_ch, H, W):
            Conv2d  → (B, out_ch, H, W)      # same-padding keeps H, W
            Conv2d  → (B, out_ch, H, W)
            Pool(2) → (B, out_ch, H/2, W/2)  # halves spatial dims

        Example:
            >>> DownBlock(1, 64)(torch.randn(8, 1, 28, 28)).shape
            torch.Size([8, 64, 14, 14])
        """
        super().__init__()

        self.block = nn.Sequential(OrderedDict([
            (f"{Block_name}_conv1",  nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding)),
            (f"{Block_name}_bn1",    nn.BatchNorm2d(out_ch)),
            (f"{Block_name}_relu1",  nn.ReLU()),
            (f"{Block_name}_conv2",  nn.Conv2d(out_ch, out_ch, kernel_size, stride, padding)),
            (f"{Block_name}_bn2",    nn.BatchNorm2d(out_ch)),
            (f"{Block_name}_relu2",  nn.ReLU()),
            (f"{Block_name}_pool",   nn.MaxPool2d(2))
        ]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)
    

class UpBlock(nn.Module):
    """
    Up-sampling block: ConvTranspose2d-BN-ReLU → Conv-BN-ReLU.

    Args:
        in_ch      : input channels
        out_ch     : output channels
        kernel_size: kernel size for both convolutions (default 3)
        stride     : stride for Conv2d                 (default 1)
        padding    : padding for both convolutions     (default 1)
        out_padding: output padding for ConvTranspose2d(default 1)
        strideT    : stride for ConvTranspose2d        (default 1)
        Block_name : name prefix for each layer

    Formulas:
        Conv2d:          H_out = floor((H_in + 2·padding - kernel_size) / stride) + 1
        ConvTranspose2d: H_out = (H_in - 1) · strideT - 2·padding + kernel_size + out_padding

    Size flow  (B, in_ch, H, W)  — with strideT=2, out_padding=1:
        ConvTranspose2d → (B, out_ch, 2H, 2W)  # doubles spatial dims
        Conv2d          → (B, out_ch, 2H, 2W)  # same-padding keeps size

    Example:
        >>> UpBlock(64, 1, strideT=2)(torch.randn(8, 64, 14, 14)).shape
        torch.Size([8, 1, 28, 28])
    """
    def __init__(self, in_ch: int, out_ch: int, 
                 kernel_size: int = 3, stride: int = 1, padding: int = 1, out_padding: int = 1,
                 strideT: int = 1, Block_name: str = "up"):
        super().__init__()
        self.block = nn.Sequential(OrderedDict([
            (f"{Block_name}_conv1",  nn.ConvTranspose2d(in_ch, out_ch, kernel_size, strideT, padding, out_padding)),
            (f"{Block_name}_bn1",    nn.BatchNorm2d(out_ch)),
            (f"{Block_name}_relu1",  nn.ReLU()),
            (f"{Block_name}_conv2",  nn.Conv2d(out_ch, out_ch, kernel_size, stride, padding)),
            (f"{Block_name}_bn2",    nn.BatchNorm2d(out_ch)),
            (f"{Block_name}_relu2",  nn.ReLU())
        ]))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = torch.concat((x, skip), dim=1)
        return self.block(x)


def debug_sequential(seq: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """Pass a tensor through a Sequential layer-by-layer, printing the shape at each step.

    Args:
        seq : nn.Sequential to debug
        x   : input tensor

    Returns:
        The final output tensor (so you can keep using it).

    Example:
        >>> block = DownBlock(1, 64, Block_name="down1")
        >>> debug_sequential(block.block, torch.randn(1, 1, 16, 16))
        Input               → torch.Size([1, 1, 16, 16])
        down1_conv1         → torch.Size([1, 64, 16, 16])
        down1_bn1           → torch.Size([1, 64, 16, 16])
        ...
    """
    print(f"{'Input':20s} → {x.shape}")
    for name, layer in seq.named_children():
        x = layer(x)
        print(f"{name:20s} → {x.shape}")
    return x