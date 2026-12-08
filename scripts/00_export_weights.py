"""Export TorchXRayVision DenseNet weights for the in-browser runner.

Run once on a computer that has torchxrayvision installed:

    python export_xrv_weights.py                       # default: densenet121-res224-all
    python export_xrv_weights.py densenet121-res224-nih
    python export_xrv_weights.py --check chest.png     # also print Python's scores for one image

It writes <weights-name>.safetensors (about 28 MB). Drop that file onto the
browser page. Use --check on the same image in both places to confirm that the
page reproduces the Python results.
"""
import json
import struct
import sys

import numpy as np
import torch
import torchxrayvision as xrv


def export(model, name):
    tensors = {}
    for key, value in model.state_dict().items():
        if key.endswith("num_batches_tracked"):
            continue
        tensors[key] = value.detach().cpu().float().numpy()

    op = getattr(model, "op_threshs", None)
    if op is not None:
        tensors["__op_threshs"] = op.detach().cpu().float().numpy().reshape(-1)

    header = {
        "__metadata__": {
            "format": "xrv-browser-1",
            "weights": name,
            "xrv_version": getattr(xrv, "__version__", "unknown"),
            "pathologies": json.dumps(list(model.pathologies)),
        }
    }
    blobs, offset = [], 0
    for key, arr in tensors.items():
        data = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[key] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        blobs.append(data)
        offset += len(data)

    head = json.dumps(header).encode("utf-8")
    head += b" " * ((8 - len(head) % 8) % 8)
    out = f"{name}.safetensors"
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for data in blobs:
            f.write(data)
    print(f"Wrote {out} ({(8 + len(head) + offset) / 1e6:.1f} MB, {len(tensors)} tensors)")


def check(model, path):
    import skimage.io
    import torchvision

    img = skimage.io.imread(path)
    img = xrv.datasets.normalize(img, 255)  # assumes an 8-bit image, like the browser
    if img.ndim == 3:
        img = img[..., :3].mean(2)
    img = img[None, ...]
    tf = torchvision.transforms.Compose(
        [xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)]
    )
    img = tf(img)
    with torch.no_grad():
        out = model(torch.from_numpy(img)[None].float())[0]
    print(f"\nPython scores for {path}:")
    for name, val in zip(model.pathologies, out.tolist()):
        print(f"  {name:28s} {val:.3f}")


def main():
    args = sys.argv[1:]
    image = None
    if "--check" in args:
        i = args.index("--check")
        image = args[i + 1]
        del args[i : i + 2]
    name = args[0] if args else "densenet121-res224-all"

    model = xrv.models.DenseNet(weights=name)
    model.eval()
    export(model, name)
    if image:
        check(model, image)


if __name__ == "__main__":
    main()
