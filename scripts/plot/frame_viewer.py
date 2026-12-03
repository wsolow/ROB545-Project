"""Step through a side-by-side video frame by frame and save the right-hand view.

The video is two images joined by a vertical black separator. Pressing "s" saves
only the part to the right of that separator as a PNG.

Controls:
    Right arrow / d : next frame
    Left arrow  / a : previous frame
    s               : save right-hand image of the current frame
    q / Esc         : quit

Usage:
    python scripts/plot/frame_viewer.py [--video grasp_recovery.mp4] [--out-dir frames/grasp_recovery]
"""

import argparse
import os

import cv2
import numpy as np

# cv2.waitKeyEx codes differ by platform/backend; accept all common ones.
LEFT_KEYS = {65361, 2424832, 81, ord("a")}
RIGHT_KEYS = {65363, 2555904, 83, ord("d")}
QUIT_KEYS = {ord("q"), 27}
SAVE_KEYS = {ord("s")}

DARK_THRESH = 25  # max pixel value for a column to count as separator


def find_separator(frame, search_frac=0.25):
    """Return (start, end) column range of the black vertical separator.

    Looks for columns that are dark in every row, within the middle
    `1 - 2*search_frac` of the width, and returns the longest such run.
    """
    h, w = frame.shape[:2]
    col_max = frame.max(axis=2).max(axis=0)
    lo, hi = int(w * search_frac), int(w * (1 - search_frac))
    dark = np.zeros(w, dtype=bool)
    dark[lo:hi] = col_max[lo:hi] < DARK_THRESH

    best, start = None, None
    for x in range(w + 1):
        if x < w and dark[x]:
            if start is None:
                start = x
        elif start is not None:
            if best is None or (x - start) > (best[1] - best[0]):
                best = (start, x)
            start = None
    return best  # end is exclusive


class FrameReader:
    """Random access over video frames, reading sequentially when possible."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {path}")
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.next_idx = 0

    def get(self, idx):
        if idx != self.next_idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.next_idx = idx + 1
        return frame

    def release(self):
        self.cap.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="grasp_recovery.mp4")
    parser.add_argument("--out-dir", default="frames/grasp_recovery")
    args = parser.parse_args()

    reader = FrameReader(args.video)
    first = reader.get(0)
    if first is None:
        raise RuntimeError("Video has no readable frames")

    sep = find_separator(first)
    if sep is None:
        raise RuntimeError("Could not find a black separator column in the video")
    crop_x = sep[1]
    print(f"Separator at columns {sep[0]}-{sep[1] - 1}; saving x >= {crop_x}")
    print(f"{reader.n_frames} frames. Left/Right to move, 's' to save, 'q' to quit.")

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.video))[0]

    win = "frame viewer"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    idx, frame = 0, first
    while True:
        display = frame.copy()
        label = f"{idx + 1}/{reader.n_frames}"
        cv2.putText(display, label, (10, display.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, display)
        cv2.setWindowTitle(win, f"{stem}  frame {label}")

        key = cv2.waitKeyEx(0)
        if key == -1 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

        if key in QUIT_KEYS:
            break
        elif key in SAVE_KEYS:
            path = os.path.join(args.out_dir, f"{stem}_frame_{idx:05d}.png")
            cv2.imwrite(path, frame[:, crop_x:])
            print(f"Saved {path}")
            continue
        elif key in RIGHT_KEYS:
            new_idx = min(idx + 1, reader.n_frames - 1)
        elif key in LEFT_KEYS:
            new_idx = max(idx - 1, 0)
        else:
            continue

        if new_idx != idx:
            new_frame = reader.get(new_idx)
            if new_frame is None:  # frame count can overestimate; clamp
                reader.n_frames = new_idx
                continue
            idx, frame = new_idx, new_frame

    reader.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
