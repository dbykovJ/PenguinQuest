# preprocess.py
import numpy as np, SimpleITK as sitk
from pathlib import Path

SPACING = (2.0, 2.0, 2.0)
HU_MIN, HU_MAX = -200, 1000          # bone-friendly window

def resample(img, is_label):
    size = [int(round(n * s / t)) for n, s, t in
            zip(img.GetSize(), img.GetSpacing(), SPACING)]
    f = sitk.ResampleImageFilter()
    f.SetOutputSpacing(SPACING); f.SetSize(size)
    f.SetOutputOrigin(img.GetOrigin()); f.SetOutputDirection(img.GetDirection())
    f.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    f.SetDefaultPixelValue(0 if is_label else -1024)
    return f.Execute(img)

def to_bone_class(lbl):               # 0 bg, 1 sacrum, 2 L hip, 3 R hip, 4 femur
    return np.where(lbl > 0, (lbl + 49) // 50, 0).astype(np.uint8)

def main(root, out):
    out = Path(out); out.mkdir(exist_ok=True, parents=True)
    for case in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        img = resample(sitk.ReadImage(str(case / "image.mha")), False)
        lbl = resample(sitk.ReadImage(str(case / "label.mha")), True)
        x = sitk.GetArrayFromImage(img).astype(np.float32)        # (D,H,W)
        x = (np.clip(x, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)
        y = to_bone_class(sitk.GetArrayFromImage(lbl))
        np.save(out / f"{case.name}_img.npy", x.astype(np.float16))
        np.save(out / f"{case.name}_lbl.npy", y)
        print(case.name, x.shape)

if __name__ == "__main__":
    main("../data", "cache")