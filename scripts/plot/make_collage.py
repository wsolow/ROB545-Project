"""Arrange saved frames into a 2x3 collage with arrows showing their order.

Frames are sorted by filename (frame index) and laid out in reading order:

    [1] -> [2] -> [3]
                   |
     +-------------+
     v
    [4] -> [5] -> [6]

Usage:
    python scripts/plot/make_collage.py [--frames-dir frames/grasp_recovery] [--out grasp_recovery_collage.png]
"""

import argparse
import glob
import os

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

ROWS, COLS = 2, 3
ARROW_COLOR = "#1f1f1f"
ARROW_KW = dict(arrowstyle="-|>", mutation_scale=18, linewidth=2.5,
                color=ARROW_COLOR, shrinkA=0, shrinkB=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", default="frames/grasp_recovery")
    parser.add_argument("--out", default="grasp_recovery_collage.png")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.frames_dir, "*.png")))
    if len(paths) != ROWS * COLS:
        raise ValueError(f"Expected {ROWS * COLS} frames in {args.frames_dir}, found {len(paths)}")
    images = [mpimg.imread(p) for p in paths]
    h, w = images[0].shape[:2]

    # Layout in inches: image tiles separated by gaps that hold the arrows.
    tile_w = 3.2
    tile_h = tile_w * h / w
    gap_x = 0.35  # horizontal gap between columns (holds -> arrows)
    gap_y = 0.4  # vertical gap between rows (holds the elbow arrow)
    margin = 0.05
    fig_w = 2 * margin + COLS * tile_w + (COLS - 1) * gap_x
    fig_h = 2 * margin + ROWS * tile_h + (ROWS - 1) * gap_y
    fig = plt.figure(figsize=(fig_w, fig_h))

    # Tile boxes in figure-fraction coords: (left, bottom, right, top).
    boxes = []
    for i, img in enumerate(images):
        r, c = divmod(i, COLS)
        left = margin + c * (tile_w + gap_x)
        top = fig_h - margin - r * (tile_h + gap_y)
        box = (left / fig_w, (top - tile_h) / fig_h, (left + tile_w) / fig_w, top / fig_h)
        boxes.append(box)
        ax = fig.add_axes([box[0], box[1], box[2] - box[0], box[3] - box[1]])
        ax.imshow(img)
        ax.set_axis_off()

    pad_x = 0.05 / fig_w  # space between arrow ends and tiles
    pad_y = 0.04 / fig_h

    for i in range(len(boxes) - 1):
        a, b = boxes[i], boxes[i + 1]
        if (i + 1) % COLS != 0:
            # Same row: straight arrow between tiles at mid-height.
            y = (a[1] + a[3]) / 2
            fig.patches.append(FancyArrowPatch(
                (a[2] + pad_x, y), (b[0] - pad_x, y),
                transform=fig.transFigure, **ARROW_KW))
        else:
            # Row change: down from bottom of tile i, across the gap, down into tile i+1.
            x_start = (a[0] + a[2]) / 2
            x_end = (b[0] + b[2]) / 2
            y_mid = (a[1] + b[3]) / 2
            fig.lines.append(Line2D(
                [x_start, x_start, x_end], [a[1] - pad_y, y_mid, y_mid],
                transform=fig.transFigure, color=ARROW_COLOR, linewidth=2.5,
                solid_joinstyle="miter", solid_capstyle="butt"))
            fig.patches.append(FancyArrowPatch(
                (x_end, y_mid), (x_end, b[3] + pad_y),
                transform=fig.transFigure, **ARROW_KW))

    fig.savefig(args.out, dpi=args.dpi, facecolor="white")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
