"""
Choose the foreground/background threshold Ri, in meters (paper, Sec. 3.1.2).

--mode auto (default)
    The heuristic of the paper. Every COLMAP point is projected in every training
    image (no visibility test) and the Distance-from-Center (DFC) map is read at the
    projected pixel. The samples go in a histogram with 10 m bins, and Ri is the
    start of the first bin, after the first populated one, that holds less than
    2.5% of the samples. With --plot_file the histogram is also saved as an image.

--mode interactive
    Opens a window with a training image and its DFC map, starting from the value of
    the heuristic (or from --initial_threshold). Pixels closer than Ri, the
    foreground, are shown in red.
      - move the mouse on the DFC map to read the distance under the cursor;
      - click on the image or on the map to set Ri to the distance of that pixel;
      - or type a value in the box and press Enter;
      - left/right arrow keys: previous/next image;
      - close the window, or press "Use this Ri", to confirm.
    It needs no keyboard input on the terminal, so it also works when started by
    automatic_pipeline.py.

The value chosen is printed as '__THRESHOLD__:<Ri>' so that other scripts can parse it.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.read_write_model import qvec2rotmat, read_model  # noqa: E402


def distance_map_path(distances_folder, image_name):
    return os.path.join(distances_folder, Path(image_name).stem + "_distance.npz")


def load_distance_map(path):
    with np.load(path) as data:
        return data["distance"]


def intrinsics(camera):
    """fx, fy, cx, cy of an undistorted camera."""
    if camera.model == "PINHOLE":
        return camera.params
    if camera.model == "SIMPLE_PINHOLE":
        f, cx, cy = camera.params
        return f, f, cx, cy
    raise ValueError(f"Camera model '{camera.model}' is not supported: use the undistorted COLMAP model "
                     "(train/sparse/0), whose cameras are PINHOLE.")


def dfc_samples(sparse_folder, distances_folder):
    """DFC value at the projection of every COLMAP point in every image that sees it in its frame."""
    cameras, images, points3D = read_model(sparse_folder)
    if not points3D:
        raise ValueError(f"No 3D points in the COLMAP model '{sparse_folder}'.")
    xyz = np.stack([p.xyz for p in points3D.values()])

    samples, used, missing = [], 0, 0
    for image in images.values():
        path = distance_map_path(distances_folder, image.name)
        if not os.path.exists(path):
            missing += 1
            continue
        dist = load_distance_map(path)
        camera = cameras[image.camera_id]
        fx, fy, cx, cy = intrinsics(camera)

        p = xyz @ qvec2rotmat(image.qvec).T + image.tvec
        p = p[p[:, 2] > 1e-6]
        u = fx * p[:, 0] / p[:, 2] + cx
        v = fy * p[:, 1] / p[:, 2] + cy
        inside = (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)

        # The DFC maps may not have the resolution of the camera
        rows = (v[inside] * dist.shape[0] / camera.height).astype(int)
        cols = (u[inside] * dist.shape[1] / camera.width).astype(int)
        samples.append(dist[rows, cols])
        used += 1

    if missing:
        print(f"Warning: {missing} image(s) of the COLMAP model have no DFC map in '{distances_folder}'.")
    if not used:
        raise ValueError(f"No DFC map found in '{distances_folder}' for the images of the COLMAP model.")

    samples = np.concatenate(samples)
    samples = samples[np.isfinite(samples) & (samples >= 0)]
    print(f"{samples.size} DFC samples from {len(points3D)} COLMAP points projected in {used} images.")
    return samples


def heuristic_threshold(samples, bin_size, fraction):
    """Start of the first bin, after the first populated one, with less than `fraction` of the samples."""
    edges = np.arange(0, samples.max() + 2 * bin_size, bin_size)
    counts, edges = np.histogram(samples, bins=edges)
    limit = fraction * counts.sum()

    first_populated = int(np.argmax(counts >= limit))
    below = np.flatnonzero(counts[first_populated + 1:] < limit)
    ri = float(edges[first_populated + 1 + below[0]])  # the last bin is always empty, so 'below' is never empty
    return ri, counts, edges


def save_histogram(counts, edges, ri, fraction, plot_file, title):
    # Not pyplot with matplotlib.use("Agg"): it would also disable the window of --mode interactive
    from matplotlib.figure import Figure

    percent = 100.0 * counts / counts.sum()
    shown = edges[:-1] < max(4 * ri, 200)
    bin_size = edges[1] - edges[0]

    fig = Figure(figsize=(10, 4.5))
    ax = fig.subplots()
    ax.bar(edges[:-1][shown], percent[shown], width=bin_size, align="edge", color="#4C78A8", edgecolor="white")
    ax.axhline(100 * fraction, color="gray", linestyle="--", linewidth=1, label=f"{100 * fraction:g}% of the samples")
    ax.axvline(ri, color="#E45756", linewidth=2, label=f"Ri = {ri:g} m")
    ax.set_xlabel("Distance from the scene center (m)")
    ax.set_ylabel("Samples in the bin (%)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(plot_file)), exist_ok=True)
    fig.savefig(plot_file, dpi=120)
    print(f"Histogram saved to {plot_file}")


class ThresholdPicker:
    """Window to choose Ri by looking at (and clicking on) the DFC maps."""

    def __init__(self, items, initial_ri, suggestion):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, TextBox

        self.plt = plt
        self.items = items  # list of (image path, DFC map path)
        self.ri = initial_ri
        self.suggestion = suggestion
        self.index = len(items) // 2

        self.fig, (self.ax_img, self.ax_dfc) = plt.subplots(1, 2, figsize=(15, 6.5))
        if self.fig.canvas.required_interactive_framework is None:
            # Without a window plt.show() returns at once, and the initial Ri would pass for the chosen one
            sys.exit(f"Cannot open the window to choose Ri: matplotlib is using the non-interactive backend "
                     f"'{plt.get_backend()}'. Use --distance_threshold auto or a value in meters instead.")
        self.fig.subplots_adjust(bottom=0.2, top=0.88, wspace=0.08)

        box_ax = self.fig.add_axes([0.30, 0.05, 0.12, 0.06])
        self.box = TextBox(box_ax, "Ri (m) ", initial=f"{self.ri:g}")
        self.box.on_submit(self.on_text)
        prev_ax = self.fig.add_axes([0.46, 0.05, 0.08, 0.06])
        next_ax = self.fig.add_axes([0.55, 0.05, 0.08, 0.06])
        use_ax = self.fig.add_axes([0.66, 0.05, 0.12, 0.06])
        self.prev_button = Button(prev_ax, "< Previous")
        self.next_button = Button(next_ax, "Next >")
        self.use_button = Button(use_ax, "Use this Ri")
        self.prev_button.on_clicked(lambda _: self.show(self.index - 1))
        self.next_button.on_clicked(lambda _: self.show(self.index + 1))
        self.use_button.on_clicked(lambda _: plt.close(self.fig))

        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.colorbar = None
        self.show(self.index)

    def show(self, index):
        from PIL import Image

        self.index = index % len(self.items)
        image_path, dfc_path = self.items[self.index]
        self.rgb = np.asarray(Image.open(image_path).convert("RGB"))
        dfc = load_distance_map(dfc_path)
        if dfc.shape != self.rgb.shape[:2]:
            dfc = np.asarray(Image.fromarray(dfc.astype(np.float32)).resize(self.rgb.shape[1::-1], Image.NEAREST))
        self.dfc = dfc
        self.name = os.path.basename(image_path)

        self.ax_dfc.clear()
        vmax = np.percentile(self.dfc[np.isfinite(self.dfc)], 99)
        im = self.ax_dfc.imshow(self.dfc, cmap="viridis", vmin=0, vmax=vmax)
        if self.colorbar is None:
            self.colorbar = self.fig.colorbar(im, ax=self.ax_dfc, fraction=0.035, label="distance from the scene center (m)")
        else:
            self.colorbar.update_normal(im)
        self.redraw()

    def redraw(self):
        self.ax_img.clear()
        overlay = self.rgb.astype(np.float32) / 255.0
        foreground = self.dfc < self.ri
        overlay[foreground] = 0.45 * overlay[foreground] + 0.55 * np.array([1.0, 0.1, 0.1])
        self.ax_img.imshow(overlay)
        self.ax_img.set_title(f"{self.name}  ({self.index + 1}/{len(self.items)})\nred: foreground (closer than Ri)")

        for artist in list(self.ax_dfc.collections):
            artist.remove()
        if np.nanmin(self.dfc) < self.ri < np.nanmax(self.dfc):
            self.ax_dfc.contour(self.dfc < self.ri, levels=[0.5], colors="red", linewidths=1)
        self.ax_dfc.set_title("Distance-from-Center map\nmove the mouse to read the distance, click to use it as Ri")

        for ax in (self.ax_img, self.ax_dfc):
            ax.set_xticks([])
            ax.set_yticks([])
        suggestion = f"suggested by the heuristic: {self.suggestion:g} m" if self.suggestion is not None else ""
        self.fig.suptitle(f"Ri = {self.ri:g} m        {suggestion}", fontsize=14)
        self.fig.canvas.draw_idle()

    def set_ri(self, value):
        self.ri = float(value)
        self.box.set_val(f"{self.ri:g}")  # calls on_text, which redraws

    def on_text(self, text):
        try:
            value = float(text)
        except ValueError:
            return
        if value > 0:
            self.ri = value
            self.redraw()

    def on_click(self, event):
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if event.button != 1 or event.inaxes not in (self.ax_img, self.ax_dfc) or (toolbar is not None and toolbar.mode):
            return  # ignore clicks while zooming or panning
        row, col = int(round(event.ydata)), int(round(event.xdata))
        if 0 <= row < self.dfc.shape[0] and 0 <= col < self.dfc.shape[1] and np.isfinite(self.dfc[row, col]):
            self.set_ri(round(float(self.dfc[row, col])))

    def on_key(self, event):
        if self.box.capturekeystrokes:
            return  # the arrow keys move the cursor in the text box
        if event.key == "right":
            self.show(self.index + 1)
        elif event.key == "left":
            self.show(self.index - 1)

    def run(self):
        self.plt.show()
        return self.ri


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sparse_folder", required=True, help="Undistorted COLMAP model of the training images (train/sparse/0).")
    parser.add_argument("--distances_folder", required=True, help="Folder with the '<image>_distance.npz' DFC maps.")
    parser.add_argument("--images_folder", default=None, help="Training images; needed by --mode interactive.")
    parser.add_argument("--mode", choices=("auto", "interactive"), default="auto")
    parser.add_argument("--bin_size", type=float, default=10.0, help="Histogram bin, in meters (paper: 10).")
    parser.add_argument("--fraction", type=float, default=0.025, help="Fraction of the samples that ends the foreground (paper: 0.025).")
    parser.add_argument("--plot_file", default=None, help="Save the histogram with the suggested Ri to this image file.")
    parser.add_argument("--initial_threshold", type=float, default=None,
                        help="Interactive mode: start from this Ri instead of computing the heuristic.")
    args = parser.parse_args()

    if args.mode == "interactive" and not args.images_folder:
        parser.error("--mode interactive needs --images_folder.")

    suggestion = None
    if args.mode == "auto" or args.initial_threshold is None:
        samples = dfc_samples(args.sparse_folder, args.distances_folder)
        suggestion, counts, edges = heuristic_threshold(samples, args.bin_size, args.fraction)
        print(f"Heuristic (bins of {args.bin_size:g} m, first bin below {100 * args.fraction:g}%): Ri = {suggestion:g} m")
        if args.plot_file:
            save_histogram(counts, edges, suggestion, args.fraction, args.plot_file,
                           f"DFC of the COLMAP points (bins of {args.bin_size:g} m)")

    ri = suggestion
    if args.mode == "interactive":
        items = []
        for name in sorted(os.listdir(args.images_folder)):
            dfc_path = distance_map_path(args.distances_folder, name)
            if os.path.exists(dfc_path):
                items.append((os.path.join(args.images_folder, name), dfc_path))
        if not items:
            parser.error(f"No image in '{args.images_folder}' has a DFC map in '{args.distances_folder}'.")
        start = args.initial_threshold if args.initial_threshold is not None else suggestion
        ri = ThresholdPicker(items, start, suggestion).run()
        print(f"Ri chosen in the window: {ri:g} m")

    print(f"__THRESHOLD__:{float(ri)}", flush=True)


if __name__ == "__main__":
    main()
