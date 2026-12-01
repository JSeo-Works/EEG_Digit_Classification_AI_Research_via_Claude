"""Phase 2 models. Input shape: (batch, channels, samples).

  eegnet     EEGNet-F1,D (Lawhern et al., 2018)
  shallow    ShallowConvNet (Schirrmeister et al., 2017)
  tcnet      EEG-TCNet: EEGNet followed by a temporal convolutional block (Ingolfsson et al., 2020)
  conformer  EEG Conformer, reduced: convolutional patch embedding + small Transformer (Song et al., 2023)
  jtnet      jitter-tolerant template network: designed in this project (see JTNet below)
  tapnet     multi-scale temporal attention-pooling network: designed in this project (see TAPNet)

The first four are re-implementations written for this project from the
papers; no code was copied from the authors' repositories or from libraries
such as braindecode, and they were not checked line by line against the
official code. Known differences from the originals:
  - EEGNet, ShallowConvNet: no max-norm weight constraints.
  - ShallowConvNet: pooling sizes are in samples; at 128 Hz (the original used
    250 Hz) pool 75 spans about twice as long, so 35 is also searched.
  - EEG-TCNet: the TCN uses F2 channels instead of a separate filter count (12).
  - EEG Conformer: 1-3 layers and 2/4 heads instead of 6 and 10, a learned
    positional embedding, pre-norm layers, and a LayerNorm + linear head instead
    of the two-layer MLP classifier. A Conformer-style variant, not the original.

Every model sees one trial at a time. No model takes neighbouring trials.
"""

import torch
from torch import nn


def n_out(module, n_channels, n_samples):
    with torch.no_grad():
        return module(torch.zeros(1, n_channels, n_samples)).shape


class EEGNetBlock(nn.Module):
    def __init__(self, n_channels, F1=8, D=2, F2=16, k1=64, k2=16, pool1=4, pool2=8, dropout=0.25):
        super().__init__()
        self.F2 = F2
        self.net = nn.Sequential(
            nn.Conv2d(1, F1, (1, k1), padding="same", bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, pool1)),
            nn.Dropout(dropout),
            nn.Conv2d(F1 * D, F1 * D, (1, k2), padding="same", groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, pool2)),
            nn.Dropout(dropout),
        )

    def forward(self, x):                      # (B, C, T) -> (B, F2, T')
        return self.net(x.unsqueeze(1)).squeeze(2)


class EEGNet(nn.Module):
    def __init__(self, n_channels, n_samples, n_classes, **kw):
        super().__init__()
        self.features = EEGNetBlock(n_channels, **kw)
        self.classifier = nn.Linear(n_out(self.features, n_channels, n_samples).numel(), n_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


class ShallowConvNet(nn.Module):
    def __init__(self, n_channels, n_samples, n_classes, n_filters=40, k_time=25, pool=75, stride=15, dropout=0.5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, n_filters, (1, k_time)),
            nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False),
            nn.BatchNorm2d(n_filters),
        )
        self.pool = nn.AvgPool2d((1, pool), stride=(1, stride))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(n_out(self._features, n_channels, n_samples).numel(), n_classes)

    def _features(self, x):
        h = self.conv(x.unsqueeze(1))
        return torch.log(torch.clamp(self.pool(h * h), min=1e-6))

    def forward(self, x):
        return self.classifier(self.dropout(self._features(x)).flatten(1))


class TCNBlock(nn.Module):
    def __init__(self, ch, k, dilation, dropout):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.c1 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.c2 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.b1, self.b2 = nn.BatchNorm1d(ch), nn.BatchNorm1d(ch)
        self.act, self.drop = nn.ELU(), nn.Dropout(dropout)

    def forward(self, x):                      # causal convolutions with a residual connection
        h = self.drop(self.act(self.b1(self.c1(nn.functional.pad(x, (self.pad, 0))))))
        h = self.drop(self.act(self.b2(self.c2(nn.functional.pad(h, (self.pad, 0))))))
        return self.act(x + h)


class EEGTCNet(nn.Module):
    def __init__(self, n_channels, n_samples, n_classes, tcn_depth=2, tcn_k=4, tcn_dropout=0.3, **kw):
        super().__init__()
        self.features = EEGNetBlock(n_channels, **kw)
        ch = self.features.F2
        self.tcn = nn.Sequential(*[TCNBlock(ch, tcn_k, 2 ** i, tcn_dropout) for i in range(tcn_depth)])
        self.classifier = nn.Linear(ch, n_classes)

    def forward(self, x):
        h = self.tcn(self.features(x))
        return self.classifier(h[:, :, -1])      # last time step, as in the original


class EEGConformer(nn.Module):
    def __init__(self, n_channels, n_samples, n_classes, emb=40, k_time=25, pool=75, stride=15,
                 depth=2, heads=4, dropout=0.5, attn_dropout=0.3):
        super().__init__()
        self.patch = nn.Sequential(
            nn.Conv2d(1, emb, (1, k_time)),
            nn.Conv2d(emb, emb, (n_channels, 1)),
            nn.BatchNorm2d(emb),
            nn.ELU(),
            nn.AvgPool2d((1, pool), stride=(1, stride)),
            nn.Dropout(dropout),
            nn.Conv2d(emb, emb, 1),
        )
        n_tok = self.patch(torch.zeros(1, 1, n_channels, n_samples)).shape[-1]
        layer = nn.TransformerEncoderLayer(emb, heads, dim_feedforward=4 * emb, dropout=attn_dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.pos = nn.Parameter(torch.zeros(1, n_tok, emb))
        self.head = nn.Sequential(nn.LayerNorm(emb * n_tok), nn.Dropout(dropout), nn.Linear(emb * n_tok, n_classes))

    def forward(self, x):
        tok = self.patch(x.unsqueeze(1)).squeeze(2).transpose(1, 2)   # (B, tokens, emb)
        return self.head(self.encoder(tok + self.pos).flatten(1))


class JTNet(nn.Module):
    """Jitter-tolerant template network. Designed in this project from the Phase 1 findings.

    Phase 1 found that (1) the information is in slow, time-locked waveforms, not
    in band power; (2) linear models (LDA, 18.8%) beat flexible models, and
    waveform features carried most of what they used; (3) xDAWN-type spatial filters were among the best features.
    A weak ERP that also moves in latency from trial to trial is blurred by any
    model with fixed time weights. JTNet keeps the linear model and adds one
    thing: each class template may slide by a few samples to meet the trial.

      1. low-pass and downsample: average pooling by `down` (128 Hz -> 64 or 32 Hz);
      2. spatial filters: K linear combinations of the channels (xDAWN-like);
      3. templates: for every class c and component k a waveform W[c, k] of the
         trial's length; the score is the dot product of W[c, k] with component k,
         taken at the best lag within +-J samples (one lag per class and component);
      4. logit_c = sum over k of the scores + bias.

    With jitter 0 the network is a low-rank linear model of the waveform (close to
    LDA on spatially filtered ERPs), so the search tests directly whether
    latency tolerance adds anything. The ingredients are old (spatial filtering as
    in xDAWN; latency alignment as in Woody, 1967); the combination was put
    together here and was not checked against the literature for an identical model.
    """

    def __init__(self, n_channels, n_samples, n_classes, K=8, down=4, jitter_ms=0, dropout=0.25, sfreq=128):
        super().__init__()
        self.down = down
        self.J = int(round(jitter_ms * sfreq / down / 1000))
        self.T = n_samples // down
        self.spatial = nn.Conv1d(n_channels, K, 1, bias=False)
        self.bn = nn.BatchNorm1d(K)
        self.drop = nn.Dropout(dropout)
        self.templates = nn.Parameter(torch.randn(n_classes, K, self.T) * (1.0 / self.T) ** 0.5)
        self.bias = nn.Parameter(torch.zeros(n_classes))

    def forward(self, x):                                       # (B, C, T)
        x = nn.functional.avg_pool1d(x[:, :, : self.T * self.down], self.down)
        z = self.drop(self.bn(self.spatial(x)))                 # (B, K, T')
        if self.J == 0:
            s = torch.einsum("bkt,ckt->bck", z, self.templates)
        else:
            zp = nn.functional.pad(z, (self.J, self.J))
            s = torch.stack([torch.einsum("bkt,ckt->bck", zp[:, :, l: l + self.T], self.templates)
                             for l in range(2 * self.J + 1)]).amax(0)
        return s.sum(2) + self.bias


class TAPNet(nn.Module):
    """Multi-scale Temporal Attention-Pooling network. The second model designed in this project.

    Put together from what Phase 1 and the first three Phase 2 searches showed
    (validation set only):
      - every top EEGNet and TCNet setting used D = 4, i.e. many spatial filters
        per temporal filter;                             -> D searched in {2, 4}
      - the best EEGNet used a 64-sample temporal kernel, the best TCNet 16 and 32:
        no single time scale wins;                       -> three kernels in parallel
                                                            (16/32/64 samples = 125/250/500 ms)
      - JTNet, whose readout has a fixed weight for every time point, was the
        weakest; TCNet, which summarizes a long stretch of time, the strongest;
        Phase 1 found the information at different times in different regions
        (375 ms occipital, after 600 ms frontal);       -> attention pooling: each head
                                                            learns where in time to look,
                                                            per trial
      - Phase 1: flexible models did not beat linear ones -> a small readout: heads x F2
                                                            values instead of F2 x time

    Layers: three temporal convolutions (F1 filters each) -> depthwise spatial
    convolution (D per filter) -> pooling to 32 Hz -> separable convolution to F2
    channels -> learned positional embedding -> `heads` attention weights over time
    (softmax) -> weighted sums of the F2 channels -> linear layer.

    readout="flatten" replaces the attention pooling with EEGNet's flatten + linear
    layer; it is used only in the ablation stage to test whether attention pooling
    is what helps. The ingredients exist in the literature (multi-scale kernels as
    in EEG-Inception, attention pooling as in many EEG networks); the combination
    was chosen here from this project's results and was not checked against the
    literature for an identical model.
    """

    def __init__(self, n_channels, n_samples, n_classes, F1=8, D=4, F2=32, heads=2, kernels=(16, 32, 64),
                 pool1=4, k2=16, dropout=0.25, readout="attn"):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Conv2d(1, F1, (1, k), padding="same", bias=False), nn.BatchNorm2d(F1)) for k in kernels)
        fc = F1 * len(kernels)
        self.body = nn.Sequential(
            nn.Conv2d(fc, fc * D, (n_channels, 1), groups=fc, bias=False),
            nn.BatchNorm2d(fc * D), nn.ELU(), nn.AvgPool2d((1, pool1)), nn.Dropout(dropout),
            nn.Conv2d(fc * D, fc * D, (1, k2), padding="same", groups=fc * D, bias=False),
            nn.Conv2d(fc * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(), nn.Dropout(dropout),
        )
        n_t = n_samples // pool1
        self.readout = readout
        if readout == "attn":
            self.pos = nn.Parameter(torch.zeros(1, F2, n_t))
            self.score = nn.Conv1d(F2, heads, 1)
            self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(heads * F2, n_classes))
        elif readout == "flatten":
            self.classifier = nn.Linear(F2 * n_t, n_classes)
        else:
            raise ValueError(readout)

    def features(self, x):                                        # (B, C, T) -> (B, F2, T/pool1)
        x = x.unsqueeze(1)
        return self.body(torch.cat([b(x) for b in self.branches], 1)).squeeze(2)

    def forward(self, x):
        h = self.features(x)
        if self.readout == "flatten":
            return self.classifier(h.flatten(1))
        w = torch.softmax(self.score(h + self.pos), dim=-1)      # (B, heads, T')
        return self.classifier(torch.einsum("bht,bft->bhf", w, h).flatten(1))


class SpectrogramCNN(nn.Module):
    """Small 2-D CNN on log-power spectrograms shaped (batch, channels, freqs, frames).

    Used only to reproduce the spectrogram-image approach of earlier studies.
    Global average pooling makes it independent of the image size.
    """

    def __init__(self, n_channels, n_samples, n_classes, width=32, dropout=0.3):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(n_channels, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(2 * w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(2 * w, n_classes)

    def forward(self, x):
        return self.classifier(self.net(x))


MODELS = {"spectro": SpectrogramCNN, "eegnet": EEGNet, "shallow": ShallowConvNet, "tcnet": EEGTCNet, "conformer": EEGConformer, "jtnet": JTNet, "tapnet": TAPNet}


def build(name, n_channels, n_samples, n_classes=10, **params):
    return MODELS[name](n_channels, n_samples, n_classes, **params)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
