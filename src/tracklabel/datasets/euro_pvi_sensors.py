"""Read raw Euro-PVI sensor frames in the paper adapter's native format."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def read_depth_points(exr_path: str | Path) -> np.ndarray:
    """Decode an upstream Euro-PVI depth EXR as float32 ``(N, 5)`` XYZUV.

    Euro-PVI stores the projected camera-frame point coordinates in the EXR's
    RGB channels, in ZYX channel order. Invalid pixels are NaN in the source
    image. The output follows the prepared release's row-major valid-pixel
    order and ``[x, y, z, u, v]`` layout.

    Requires the pinned ``OpenEXR==3.4.4`` reader. It is imported lazily so
    replaying saved evaluations and using prepared sensor arrays do not need
    the EXR dependency.
    """
    try:
        import OpenEXR
    except ImportError as exc:
        raise RuntimeError(
            "Reading raw Euro-PVI LiDAR EXRs requires OpenEXR==3.4.4"
        ) from exc

    with OpenEXR.File(str(exr_path)) as exr:
        channels = exr.channels()
        if "RGB" not in channels:
            raise ValueError(f"Expected Euro-PVI EXR RGB channels: {exr_path}")
        zyx = np.asarray(channels["RGB"].pixels, dtype=np.float32)
        if zyx.ndim != 3 or zyx.shape[-1] != 3:
            raise ValueError(f"Expected an HxWx3 Euro-PVI EXR: {exr_path}")

        data_window = exr.header().get("dataWindow")
        if data_window is None:
            raise ValueError(f"Missing EXR data window: {exr_path}")
        (x_min, y_min), (x_max, y_max) = data_window
        x_min, y_min = int(x_min), int(y_min)
        if (int(x_max) - x_min + 1, int(y_max) - y_min + 1) != (zyx.shape[1], zyx.shape[0]):
            raise ValueError(f"EXR data window and pixel array disagree: {exr_path}")

        valid = np.isfinite(zyx).all(axis=2)
        v, u = np.nonzero(valid)
        xyz = zyx[valid, ::-1]
        points = np.empty((len(xyz), 5), dtype=np.float32)
        points[:, :3] = xyz
        points[:, 3] = u + x_min
        points[:, 4] = v + y_min
        return points
