"""
Saliency prediction models.

Five models, selected with config["model"]["name"]:

  "unet"                 Classical U-Net: its own conv encoder (trained from scratch, no pretrained
                         weights) + decoder with skip connections. Returns one saliency map.
  "base_resnet"          Pretrained ResNet encoder + U-Net decoder (skip connections from every
                         encoder stage). Returns one saliency map.
  "intermediate_fusion"  Same encoder, but several encoder stages each get their own U-Net
                         decoder branch; the branch maps are fused by a learned 1x1 conv.
                         Returns the fused map plus the per-branch maps (deep supervision).
  "advanced_transformer" The fusion model with a hierarchical transformer encoder (PVT-v2).
  "vgg_dva"              Replica of "Deep Visual Attention Prediction" (Wang & Shen, 2018): VGG16
                         conv layers, three branches (conv3-3, conv4-3, conv5-3), each decoded by
                         plain deconvolutions (no skip connections) and fused by a 1x1 conv.

What forward(x) returns:
  - unet, base_resnet:                a tensor [B, 1, H, W]
  - fusion models and vgg_dva:        a dict {"fused": [B,1,H,W], "aux": [map, map, ...]}
`unwrap_prediction` turns either into (fused_map, aux_maps_or_None), so the training and
evaluation code does not need to care which model it is running.

Every saliency map is a sigmoid output, i.e. its values lie in [0, 1].

To add a model: write an nn.Module whose forward returns one of the two shapes above, then
register it in `build_model` and `MODEL_DEFAULTS`.
"""
import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

# Backbone and fused encoder stages used when config["model"] leaves them as null.
# "backbone": None means the model has no timm backbone (it is built from scratch).
MODEL_DEFAULTS = {
    "unet":                 {"backbone": None,        "out_indices": None},
    "base_resnet":          {"backbone": "resnet34",  "out_indices": None},
    "intermediate_fusion":  {"backbone": "resnet34",  "out_indices": (2, 3, 4)},
    "advanced_transformer": {"backbone": "pvt_v2_b0", "out_indices": (1, 2, 3)},
    "vgg_dva":              {"backbone": "vgg16",     "out_indices": (2, 3, 4)},
}


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class DoubleConv(nn.Sequential):
    """Two 3x3 convolutions, each followed by ReLU (and BatchNorm before the ReLU if requested)."""

    def __init__(self, in_ch, out_ch, use_batchnorm=True):
        def conv_block(c_in, c_out):
            layers = [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=not use_batchnorm)]
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(c_out))
            layers.append(nn.ReLU(inplace=True))
            return layers

        super().__init__(*conv_block(in_ch, out_ch), *conv_block(out_ch, out_ch))


class UpBlock(nn.Module):
    """
    One decoder stage: upsample x2, optionally concatenate a skip feature map from the
    encoder, then apply a DoubleConv.

    use_batchnorm=True puts a BatchNorm layer after each convolution; False leaves it out.
    """

    def __init__(self, in_ch, skip_ch, out_ch, use_batchnorm=True):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch, use_batchnorm)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class SaliencyHead(nn.Module):
    """1x1 convolution + sigmoid: turns feature channels into one saliency map in [0, 1]."""

    def __init__(self, in_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.conv(x))


# ---------------------------------------------------------------------------
# unet: classical U-Net, trained from scratch
# ---------------------------------------------------------------------------

class UNet(nn.Module):
    """
    Classical U-Net (Ronneberger et al., 2015) with its own encoder, trained from scratch.

    Encoder: 4 levels of DoubleConv + 2x2 max-pool (64, 128, 256, 512 channels), then a 1024-channel
    bottleneck. Decoder: 4 UpBlocks, each upsamples, concatenates the encoder feature map of the
    same resolution (skip connection) and applies a DoubleConv. The input height and width should
    be divisible by 16 (the default 256 is).

    The encoder is not called `.encoder` on purpose: there is no pretrained part, so the optimizer
    must train everything with the same learning rate.
    """

    def __init__(self, use_batchnorm=True, channels=(64, 128, 256, 512), bottleneck_ch=1024):
        super().__init__()
        self.enc_blocks = nn.ModuleList()
        in_ch = 3
        for ch in channels:
            self.enc_blocks.append(DoubleConv(in_ch, ch, use_batchnorm))
            in_ch = ch
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(channels[-1], bottleneck_ch, use_batchnorm)

        self.up_blocks = nn.ModuleList()
        cur_ch = bottleneck_ch
        for skip_ch in reversed(channels):
            self.up_blocks.append(UpBlock(cur_ch, skip_ch, skip_ch, use_batchnorm))
            cur_ch = skip_ch
        self.head = SaliencyHead(cur_ch)

    def forward(self, x):
        skips = []
        for block in self.enc_blocks:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up_block, skip in zip(self.up_blocks, reversed(skips)):
            x = up_block(x, skip)
        return self.head(x)  # [B, 1, H, W]


# ---------------------------------------------------------------------------
# base_resnet: encoder + U-Net decoder
# ---------------------------------------------------------------------------

class BaseSaliencyNet(nn.Module):
    """
    U-Net-style encoder-decoder. The encoder exposes every stage it has; the decoder walks
    back up from the deepest stage and, at each step, concatenates the encoder feature map of
    the matching resolution (a skip connection), so fine spatial detail is not lost.
    """

    def __init__(self, backbone_name="resnet34", pretrained=True, use_batchnorm=True):
        super().__init__()
        # features_only=True returns every stage of the backbone, shallow -> deep.
        self.encoder = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
        chs = self.encoder.feature_info.channels()  # e.g. [64, 64, 128, 256, 512]

        # Deepest stage is the decoder's starting point; every shallower stage is a skip.
        self.up_blocks = nn.ModuleList()
        cur_ch = chs[-1]
        for skip_ch in reversed(chs[:-1]):
            out_ch = max(skip_ch, 16)
            self.up_blocks.append(UpBlock(cur_ch, skip_ch, out_ch, use_batchnorm))
            cur_ch = out_ch
        # The shallowest encoder stage is already downsampled (e.g. stride 2), so one more
        # upsampling step without a skip brings the map back to the input resolution.
        self.final_up = UpBlock(cur_ch, 0, max(cur_ch // 2, 16), use_batchnorm)
        self.head = SaliencyHead(max(cur_ch // 2, 16))

    def forward(self, x):
        input_size = x.shape[-2:]
        feats = self.encoder(x)  # shallow -> deep

        out = feats[-1]
        for up_block, skip in zip(self.up_blocks, reversed(feats[:-1])):
            out = up_block(out, skip)
        out = self.head(self.final_up(out))

        if out.shape[-2:] != input_size:
            out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)
        return out  # [B, 1, H, W]


# ---------------------------------------------------------------------------
# intermediate_fusion / advanced_transformer: multi-depth fusion + deep supervision
# ---------------------------------------------------------------------------

class FusionSaliencyNet(nn.Module):
    """
    Works with any timm backbone that supports features_only=True and has several stages:
    CNNs such as resnet*, or hierarchical transformers such as pvt_v2_*, swin_*.

    The encoder stages listed in `out_indices` each get their own small U-Net decoder branch
    that produces a saliency map (the "aux" maps, trained with deep supervision). A learned 1x1
    convolution over the stacked branch maps gives the final "fused" map. Shallower encoder
    stages that are not in `out_indices` are still used as skip connections.

    A branch runs out of skip connections once it upsamples past the shallowest stage the
    backbone exposes (PVT-v2 starts at stride 4, so its last upsampling steps have no skip).
    """

    def __init__(self, backbone_name="resnet34", pretrained=True, out_indices=(2, 3, 4),
                 use_batchnorm=True):
        super().__init__()
        self.out_indices = tuple(out_indices)
        self.encoder = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
        all_chs = self.encoder.feature_info.channels()          # shallow -> deep, ALL stages
        all_reductions = self.encoder.feature_info.reduction()  # downsampling factor per stage

        self.decoders = nn.ModuleList()
        self.heads = nn.ModuleList()
        self.skip_indices = []  # per branch: encoder stages used as skips, deepest first

        for idx in self.out_indices:
            ch, reduction = all_chs[idx], all_reductions[idx]
            n_ups = max(int(round(math.log2(reduction))), 1)  # x2 upsamplings back to full size

            shallower = [j for j in range(idx) if all_reductions[j] < reduction]
            shallower.sort(key=lambda j: -all_reductions[j])
            branch_skips = shallower[:n_ups]
            self.skip_indices.append(branch_skips)

            blocks = nn.ModuleList()
            cur_ch = ch
            for step in range(n_ups):
                skip_ch = all_chs[branch_skips[step]] if step < len(branch_skips) else 0
                out_ch = max(cur_ch // 2, 16)
                blocks.append(UpBlock(cur_ch, skip_ch, out_ch, use_batchnorm))
                cur_ch = out_ch
            self.decoders.append(blocks)
            self.heads.append(SaliencyHead(cur_ch))

        # Fusion: reads the stacked branch maps (one channel per branch).
        self.final_head = SaliencyHead(len(self.out_indices))

    def forward(self, x):
        input_size = x.shape[-2:]
        feats = self.encoder(x)  # ALL stages, shallow -> deep

        aux_maps = []
        for branch, idx in enumerate(self.out_indices):
            out = feats[idx]
            skips = self.skip_indices[branch]
            for step, up_block in enumerate(self.decoders[branch]):
                skip = feats[skips[step]] if step < len(skips) else None
                out = up_block(out, skip)
            out = self.heads[branch](out)
            if out.shape[-2:] != input_size:
                out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)
            aux_maps.append(out)

        fused = self.final_head(torch.cat(aux_maps, dim=1))  # [B, 1, H, W]
        return {"fused": fused, "aux": aux_maps}


# ---------------------------------------------------------------------------
# vgg_dva: replica of Wang & Shen (2018), "Deep Visual Attention Prediction"
# ---------------------------------------------------------------------------

class DVASaliencyNet(nn.Module):
    """
    VGG16 conv layers only (pool5 and the fully connected layers are dropped). Three branches read
    conv3-3 (stride 4, 256 ch), conv4-3 (stride 8, 512 ch) and conv5-3 (stride 16, 512 ch). Each
    branch is a stack of deconvolution layers (ConvTranspose2d 4x4, stride 2, + ReLU), one per x2 of
    its stride (2, 3 and 4 layers), with the channel count halving down to 32; then a 1x1 conv +
    sigmoid gives the branch's saliency map. There are NO skip connections. A learned 1x1 conv over
    the three stacked branch maps ("attention fusion") gives the final map. Every branch map and the
    fused map are supervised during training (deep supervision, via the "aux" output).

    use_batchnorm=True adds BatchNorm after each deconvolution; the paper has none, so set it to
    False for a strict replica. VGG16 itself has no BatchNorm in either case.
    """

    def __init__(self, backbone_name="vgg16", pretrained=True, out_indices=(2, 3, 4),
                 use_batchnorm=True):
        super().__init__()
        self.out_indices = tuple(out_indices)
        # Asking timm only for these stages also drops everything after the deepest one (pool5).
        self.encoder = timm.create_model(backbone_name, pretrained=pretrained, features_only=True,
                                         out_indices=self.out_indices)
        chs = self.encoder.feature_info.channels()          # e.g. [256, 512, 512]
        reductions = self.encoder.feature_info.reduction()  # e.g. [4, 8, 16]

        self.decoders = nn.ModuleList()
        self.heads = nn.ModuleList()
        for ch, reduction in zip(chs, reductions):
            n_ups = max(int(round(math.log2(reduction))), 1)  # x2 upsamplings back to full size
            layers, cur_ch = [], ch
            for step in range(n_ups):
                out_ch = 32 * 2 ** (n_ups - 1 - step)         # ..., 128, 64, 32
                layers.append(nn.ConvTranspose2d(cur_ch, out_ch, kernel_size=4, stride=2, padding=1,
                                                 bias=not use_batchnorm))
                if use_batchnorm:
                    layers.append(nn.BatchNorm2d(out_ch))
                layers.append(nn.ReLU(inplace=True))
                cur_ch = out_ch
            self.decoders.append(nn.Sequential(*layers))
            self.heads.append(SaliencyHead(cur_ch))

        self.final_head = SaliencyHead(len(chs))  # fusion of the branch maps

    def forward(self, x):
        input_size = x.shape[-2:]
        feats = self.encoder(x)  # one feature map per branch, shallow -> deep

        aux_maps = []
        for feat, decoder, head in zip(feats, self.decoders, self.heads):
            out = head(decoder(feat))
            if out.shape[-2:] != input_size:
                out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)
            aux_maps.append(out)

        fused = self.final_head(torch.cat(aux_maps, dim=1))  # [B, 1, H, W]
        return {"fused": fused, "aux": aux_maps}


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_model(config: dict) -> nn.Module:
    """Builds the model described by config["model"]. A null `backbone` / `out_indices` falls back
    to the defaults of that model (MODEL_DEFAULTS)."""
    model_cfg = config["model"]
    name = model_cfg["name"]
    if name not in MODEL_DEFAULTS:
        raise ValueError(f"Unknown model name: {name!r}. Choose one of {list(MODEL_DEFAULTS)}.")

    backbone = model_cfg.get("backbone") or MODEL_DEFAULTS[name]["backbone"]
    pretrained = model_cfg.get("pretrained", True)
    use_batchnorm = model_cfg.get("use_batchnorm", True)

    if name == "unet":
        return UNet(use_batchnorm)  # no backbone, no pretrained weights
    if name == "base_resnet":
        return BaseSaliencyNet(backbone, pretrained, use_batchnorm)

    out_indices = tuple(model_cfg.get("out_indices") or MODEL_DEFAULTS[name]["out_indices"])
    if name == "vgg_dva":
        return DVASaliencyNet(backbone, pretrained, out_indices, use_batchnorm)
    return FusionSaliencyNet(backbone, pretrained, out_indices, use_batchnorm)


def unwrap_prediction(pred):
    """Either return type -> (fused_map, aux_maps_or_None)."""
    if isinstance(pred, dict):
        return pred["fused"], pred["aux"]
    return pred, None
