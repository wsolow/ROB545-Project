"""Step through a video frame by frame and save the full current frame.

Same as frame_viewer.py, but saves the whole frame instead of cropping to
the right of a black separator.

Controls:
    Right arrow / d : next frame
    Left arrow  / a : previous frame
    s               : save the current frame
    q / Esc         : quit

Usage:
    python scripts/plot/frame_saver.py --video ibvs.mp4 [--out-dir frames/ibvs]
"""

import argparse
import os

import cv2

from frame_viewer import FrameReader, LEFT_KEYS, QUIT_KEYS, RIGHT_KEYS, SAVE_KEYS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out-dir", default=None,
                        help="defaults to frames/<video name>")
    args = parser.parse_args()

    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = args.out_dir or os.path.join("frames", stem)

    reader = FrameReader(args.video)
    first = reader.get(0)
    if first is None:
        raise RuntimeError("Video has no readable frames")
    print(f"{reader.n_frames} frames. Left/Right to move, 's' to save, 'q' to quit.")

    os.makedirs(out_dir, exist_ok=True)

    win = "frame saver"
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
            path = os.path.join(out_dir, f"{stem}_frame_{idx:05d}.png")
            cv2.imwrite(path, frame)  # full frame, no overlay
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
