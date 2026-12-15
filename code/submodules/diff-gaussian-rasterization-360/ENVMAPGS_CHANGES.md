# Changes made for EnvMap-GS

This folder is a copy of [inuex35/360-diff-gaussian-rasterization](https://github.com/inuex35/360-diff-gaussian-rasterization) at commit `5dbfcf0` ("fix distance in_sphere function"), with [glm](https://github.com/g-truc/glm) at commit `5c46b9c` in `third_party/glm`. It adds an equirectangular (spherical) camera to the 3DGS rasterizer. In this repository it is used only for rendering, by `code/GS-firstPass/render_spherical.py`, never for training.

Changes from the original:

- **Package name.** The Python package is renamed from `diff_gaussian_rasterization` to `diff_gaussian_rasterization_360` (folder and `setup.py`), so that it can be installed in the same environment as the standard rasterizer in `../diff-gaussian-rasterization`.
- **Windows build.** `cuda_rasterizer/auxiliary.h` defines `_USE_MATH_DEFINES` and includes `<cmath>` and `<corecrt_math_defines.h>`, so that `M_PI` is available.
- **Far limit.** Gaussians farther than 100 units from the camera were discarded (`in_sphere` in `auxiliary.h`, and the depth normalization in `forward.cu`). The background shell of some scenes is farther than that (Person: about 114 units), so the limit is now 10^6.
- **Footprint of the Gaussians.** `computesphericalCov2D` in `forward.cu` used, for every direction, the Jacobian of a pinhole camera looking along +z. The Gaussians had the right shape only around the center of the image; far from it they were squeezed, down to thin lines at 90 degrees, which left gaps in the sky and at the sides. It now uses the exact Jacobian of the equirectangular projection. The backward pass is unchanged, so this copy must not be used for training.

The license is unchanged, see `LICENSE.md`.
