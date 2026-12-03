"""Split a grid image into its sub-images by detecting whitespace gutters.

Usage: python split_grid.py <image> <out_dir> [--thresh 235] [--frac 0.98]
"""
import argparse
import os

import numpy as np
from PIL import Image


def find_segments(is_white: np.ndarray, min_len: int = 10):
    """Return (start, end) spans of consecutive non-white indices."""
    segs, start = [], None
    for i, w in enumerate(is_white):
        if not w and start is None:
            start = i
        elif w and start is not None:
            if i - start >= min_len:
                segs.append((start, i))
            start = None
    if start is not None and len(is_white) - start >= min_len:
        segs.append((start, len(is_white)))
    return segs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("out_dir")
    p.add_argument("--thresh", type=int, default=235, help="min channel value counted as white")
    p.add_argument("--frac", type=float, default=0.98, help="fraction of white pixels for a gutter line")
    args = p.parse_args()

    img = Image.open(args.image).convert("RGB")
    arr = np.asarray(img)
    white = (arr >= args.thresh).all(axis=2)

    rows = find_segments(white.mean(axis=1) >= args.frac)
    cols = find_segments(white.mean(axis=0) >= args.frac)
    print(f"Found {len(rows)} rows x {len(cols)} cols")

    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.image))[0]
    ext = os.path.splitext(args.image)[1]
    for r, (y0, y1) in enumerate(rows):
        for c, (x0, x1) in enumerate(cols):
            out = os.path.join(args.out_dir, f"{base}_r{r}_c{c}{ext}")
            img.crop((x0, y0, x1, y1)).save(out, quality=95)
            print(f"{out}: {x1 - x0}x{y1 - y0}")


if __name__ == "__main__":
    main()
