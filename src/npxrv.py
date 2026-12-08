"""NumPy re-implementation of the TorchXRayVision DenseNet-121 forward pass.

Loads the weights exported by export_xrv_weights.py and reproduces
xrv.models.DenseNet(weights=...) in eval mode, including the op_threshs
calibration, plus the same preprocessing as the xrv README pipeline.
"""
import json
import struct

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import skimage.io
import skimage.transform

EPS = 1e-5


def load_weights(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        base = 8 + n
        buf = f.read()
    meta = head.pop("__metadata__", {})
    W = {}
    for k, info in head.items():
        s, e = info["data_offsets"]
        W[k] = np.frombuffer(buf[s:e], dtype="<f4").reshape(info["shape"]).copy()
    return W, meta


class DenseNet:
    def __init__(self, path):
        self.W, meta = load_weights(path)
        self.pathologies = json.loads(meta["pathologies"])
        self.thr = self.W.get("__op_threshs", self.W.get("op_threshs"))
        # pre-compute BN scale/shift
        self.bn = {}
        for k in self.W:
            if k.endswith(".running_mean"):
                p = k[: -len(".running_mean")]
                g, b = self.W[p + ".weight"], self.W[p + ".bias"]
                m, v = self.W[p + ".running_mean"], self.W[p + ".running_var"]
                sc = g / np.sqrt(v + EPS)
                self.bn[p] = (sc.astype(np.float32)[None, :, None, None],
                              (b - m * sc).astype(np.float32)[None, :, None, None])
        self.blocks = []
        for b in range(1, 5):
            n = 0
            while f"features.denseblock{b}.denselayer{n + 1}.conv1.weight" in self.W:
                n += 1
            self.blocks.append(n)
        self.Wc = self.W["classifier.weight"]
        self.bc = self.W["classifier.bias"]

    def _bnrelu(self, x, p):
        sc, sh = self.bn[p]
        return np.maximum(x * sc + sh, 0, dtype=np.float32)

    @staticmethod
    def _conv1x1(x, w):
        N, C, H, Wd = x.shape
        O = w.shape[0]
        y = np.matmul(w.reshape(O, C), x.reshape(N, C, H * Wd))
        return y.reshape(N, O, H, Wd)

    @staticmethod
    def _conv3x3(x, w):
        N, C, H, Wd = x.shape
        O = w.shape[0]
        xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        win = sliding_window_view(xp, (3, 3), axis=(2, 3))  # N,C,H,W,3,3
        col = win.transpose(0, 2, 3, 1, 4, 5).reshape(N * H * Wd, C * 9)
        y = col @ w.reshape(O, C * 9).T
        return y.reshape(N, H, Wd, O).transpose(0, 3, 1, 2)

    def features(self, x):
        """x: (N,1,224,224) float32 in [-1024,1024]. Returns relu(norm5) (N,1024,7,7)."""
        W = self.W
        N = x.shape[0]
        xp = np.pad(x, ((0, 0), (0, 0), (3, 3), (3, 3)))
        win = sliding_window_view(xp[:, 0], (7, 7), axis=(1, 2))[:, ::2, ::2]  # N,112,112,7,7
        h = win.reshape(N * 112 * 112, 49) @ W["features.conv0.weight"].reshape(64, 49).T
        h = h.reshape(N, 112, 112, 64).transpose(0, 3, 1, 2)
        h = self._bnrelu(h, "features.norm0")
        hp = np.pad(h, ((0, 0), (0, 0), (1, 1), (1, 1)))  # post-ReLU so zero pad == -inf pad
        h = sliding_window_view(hp, (3, 3), axis=(2, 3))[:, :, ::2, ::2].max(axis=(4, 5))
        for bi, n in enumerate(self.blocks, start=1):
            C0 = h.shape[1]
            buf = np.empty((N, C0 + 32 * n, h.shape[2], h.shape[3]), np.float32)
            buf[:, :C0] = h
            c = C0
            for l in range(1, n + 1):
                p = f"features.denseblock{bi}.denselayer{l}"
                y = self._bnrelu(buf[:, :c], p + ".norm1")
                y = self._conv1x1(y, W[p + ".conv1.weight"])
                y = self._bnrelu(y, p + ".norm2")
                y = self._conv3x3(y, W[p + ".conv2.weight"])
                buf[:, c:c + 32] = y
                c += 32
            h = buf
            t = f"features.transition{bi}"
            if t + ".conv.weight" in W:
                h = self._conv1x1(self._bnrelu(h, t + ".norm"), W[t + ".conv.weight"])
                Nn, C, H, Wd = h.shape
                h = h.reshape(Nn, C, H // 2, 2, Wd // 2, 2).mean(axis=(3, 5))
        return self._bnrelu(h, "features.norm5")

    def head(self, fmap):
        pooled = fmap.mean(axis=(2, 3))
        logits = pooled @ self.Wc.T + self.bc
        p = 1 / (1 + np.exp(-logits))
        if self.thr is not None:
            t = self.thr[None, :]
            with np.errstate(invalid="ignore", divide="ignore"):
                p = np.where(p < t, p / (t * 2), 1 - (1 - p) / ((1 - t) * 2))
        return p, pooled, logits

    def cams(self, fmap):
        """Class activation maps (N,18,7,7): exact decomposition of the logit."""
        return np.einsum("nchw,kc->nkhw", fmap, self.Wc)


def preprocess(path, mode="mean"):
    """xrv pipeline: normalize(img,255) -> grayscale -> XRayCenterCrop -> XRayResizer(224)."""
    img = skimage.io.imread(path)
    if img.dtype != np.uint8:
        raise ValueError(f"{path}: expected 8-bit image, got {img.dtype}")
    img = (2 * (img.astype(np.float32) / 255) - 1.0) * 1024
    if img.ndim == 3:
        img = img[..., 0] if mode == "first" else img[..., :3].mean(2)
    img = img[None]
    _, y, x = img.shape
    cs = min(y, x)
    sx, sy = x // 2 - cs // 2, y // 2 - cs // 2
    img = img[:, sy:sy + cs, sx:sx + cs]
    img = skimage.transform.resize(img, (1, 224, 224), mode="constant", preserve_range=True).astype(np.float32)
    return img
