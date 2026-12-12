"""Opt-in original-grid line witness. It never interpolates unknown cells."""
import math

import numpy as np
from scipy import ndimage

from opening_fixture_probe import OCCUPIED, observe

LENGTH_M = .50
HALF_BAND_M = .10


def observed_wall_reach(raw, scale, center_yx, cos_a, sin_a, direction):
    """Measure seed-connected occupied projection along one wall shoulder.

    8-connectivity preserves diagonal raster strokes. The band prevents a path
    wandering via unrelated furniture; unknown/free cells never enter the path.
    The seed is the already-observed shoulder cell, not a search over islands.
    """
    sy, sx = center_yx
    radius = math.ceil((LENGTH_M + HALF_BAND_M) / scale) + 1
    ya, yb = max(0, sy-radius), min(raw.shape[0], sy+radius+1)
    xa, xb = max(0, sx-radius), min(raw.shape[1], sx+radius+1)
    dy, dx = np.ogrid[ya-sy:yb-sy, xa-sx:xb-sx]
    along = direction * (-sin_a * dx + cos_a * dy) * scale
    across = (cos_a * dx + sin_a * dy) * scale
    legal = ((raw[ya:yb, xa:xb] == OCCUPIED) &
             (np.abs(across) <= HALF_BAND_M + scale / 2) &
             (along >= -scale / 2) & (along <= LENGTH_M + scale))
    labels, _ = ndimage.label(legal, structure=np.ones((3, 3), dtype=bool))
    seed = labels[sy-ya, sx-xa]
    return float(along[labels == seed].max()) if seed else 0.


def trace_observer(raw, resolution, bearing, *, offset_xy_m=(0., 0.)):
    return observe(raw, resolution, bearing, offset_xy_m=offset_xy_m,
                   trace_reach=observed_wall_reach, trace_length_m=LENGTH_M)
