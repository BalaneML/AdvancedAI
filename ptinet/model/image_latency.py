"""Opt-in image branch alternatives for JAAD latency experiments."""
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from model.clstm import ConvLSTM


class MobileTemporal(nn.Module):
    """A 32-D GRU state feeds the existing h/c projections."""

    def __init__(self):
        super().__init__()
        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.pool = backbone.avgpool
        self.gru = nn.GRU(backbone.classifier[0].in_features, 32, batch_first=True)
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.cached_prefix = None
        self.update_cached_prefix = False

    def encode(self, frames):
        batch, length, channels, height, width = frames.shape
        inputs = (frames.reshape(-1, channels, height, width) - self.mean) / self.std
        return self.pool(self.features(inputs)).reshape(batch, length, -1)

    def forward(self, frames):
        if self.cached_prefix is None:
            features = self.encode(frames)
        else:
            features = torch.cat((self.cached_prefix, self.encode(frames[:, -1:])), dim=1)
        if self.update_cached_prefix:
            self.cached_prefix = features[:, 1:].detach().contiguous()
        _, state = self.gru(features)
        state = state[-1, :, :, None, None]
        return [], (state, state)


def build_image_encoder(args):
    variant = args.image_latency_variant
    if variant == 'mobile':
        return MobileTemporal()
    channels, kernel, stride = [128, 64, 64, 32, 32], 3, 1
    if variant == 'paper':
        channels, kernel, stride = [32, 32, 32], 5, 2
    elif variant in ('first32', 'first64'):
        channels[0] = int(variant.removeprefix('first'))
    elif variant != 'original':
        raise ValueError(f'Unknown image latency variant: {variant}')
    frames = args.image_latency_frames
    net = ConvLSTM(3, channels, kernel, stride, step=frames, effective_step=[frames - 1])
    if variant == 'paper' or args.image_latency_fp16:
        for cell in net._all_layers:
            cell.adaptive_hidden = True
    return net
