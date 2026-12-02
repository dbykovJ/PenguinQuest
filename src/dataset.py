# dataset.py
import numpy as np, torch
from pathlib import Path
from torch.utils.data import Dataset

class PengwinPatches(Dataset):
    def __init__(self, cache_dir, patch=(96, 96, 96), fg_prob=0.7):
        self.imgs = sorted(Path(cache_dir).glob("*_img.npy"))
        self.patch, self.fg_prob = patch, fg_prob

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        x = np.load(self.imgs[i], mmap_mode="r")
        y = np.load(str(self.imgs[i]).replace("_img", "_lbl"), mmap_mode="r")
        D, H, W = x.shape
        starts = []
        if np.random.rand() < self.fg_prob:
            fg = np.argwhere(y[::2, ::2, ::2] > 0) * 2        # subsampled for speed
            c = fg[np.random.randint(len(fg))]
        else:
            c = np.array([np.random.randint(D), np.random.randint(H), np.random.randint(W)])
        for ci, n, p in zip(c, (D, H, W), self.patch):
            starts.append(int(np.clip(ci - p // 2, 0, max(n - p, 0))))
        sl = tuple(slice(s, s + p) for s, p in zip(starts, self.patch))
        xp = np.asarray(x[sl], dtype=np.float32)
        yp = np.asarray(y[sl], dtype=np.int64)
        # pad if the volume is smaller than the patch
        pad = [(0, p - s) for p, s in zip(self.patch, xp.shape)]
        xp = np.pad(xp, pad); yp = np.pad(yp, pad)
        return torch.from_numpy(xp)[None], torch.from_numpy(yp)   # (1,D,H,W), (D,H,W)