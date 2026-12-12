"""Separate observed geometric openings from locally certified disk crossings."""
import math

import numpy as np
from scipy import ndimage

from opening_fixture_probe import CONNECTIVITY, FREE

HALF_DEPTH_M = .60
SIDE_START_M = .35


def assess(raw, resolution, candidates, radius_m):
    """Certify a local swept-disk path independently for each observed aperture.

    Inputs are original normalized raster and diagnostic candidates, not room
    labels. No implication is made about reaching the aperture from elsewhere.
    """
    if (raw.ndim != 2 or min(raw.shape) < 3 or not math.isfinite(resolution)
            or resolution <= 0 or not math.isfinite(radius_m) or radius_m <= 0):
        raise ValueError("need a 2-D raster, positive resolution and disk radius")
    if not candidates:
        return []
    known_free = raw == FREE
    distance = ndimage.distance_transform_edt(np.pad(known_free, 1))[1:-1, 1:-1]
    # Distance to blocked pixel centers minus half the obstacle square's
    # diagonal bounds center clearance. Subtract half a face-neighbor step
    # to cover every point along the edge of the four-connected path.
    clear = known_free & (distance * resolution >=
                          radius_m + resolution * (math.sqrt(.5) + .5))
    origin_y, origin_x = (np.asarray(raw.shape) - 1) * .5
    rows = []
    for candidate in candidates:
        x, y = candidate["xy_m"]
        bearing, width = candidate["bearing_deg"], candidate["width_m"]
        if width is None or not all(math.isfinite(a) for a in (x,y,bearing,width)) or width <= 0:
            raise ValueError("need finite geometry and a positive observed aperture width")
        c, s = math.cos(math.radians(bearing)), math.sin(math.radians(bearing))
        half_width = width * .5 + resolution
        ext_x = abs(c)*HALF_DEPTH_M + abs(s)*half_width
        ext_y = abs(s)*HALF_DEPTH_M + abs(c)*half_width
        cx, cy = origin_x + x/resolution, origin_y + y/resolution
        x0, x1 = max(0, math.floor(cx-ext_x/resolution)), min(raw.shape[1], math.ceil(cx+ext_x/resolution)+1)
        y0, y1 = max(0, math.floor(cy-ext_y/resolution)), min(raw.shape[0], math.ceil(cy+ext_y/resolution)+1)
        traversable = False
        if x0 < x1 and y0 < y1:
            py, px = np.ogrid[y0:y1, x0:x1]
            dx, dy = (px-cx)*resolution, (py-cy)*resolution
            u, v = c*dx+s*dy, -s*dx+c*dy
            local = clear[y0:y1,x0:x1] & (abs(u)<=HALF_DEPTH_M) & (abs(v)<=half_width)
            labels, _ = ndimage.label(local, structure=CONNECTIVITY)
            left = set(np.unique(labels[u <= -SIDE_START_M])) - {0}
            right = set(np.unique(labels[u >= SIDE_START_M])) - {0}
            traversable = bool(left & right)
        rows.append({"candidate": candidate, "radius_m":radius_m,"traversable":traversable,
                     "status":"local_disk_path" if traversable else "not_certified"})
    return rows
