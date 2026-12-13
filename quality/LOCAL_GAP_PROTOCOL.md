# Experimental local wall-gap continuation, after area-first R3

Compare exact R3 versus R3 plus an experimental local bridge after the existing
Hough pass. Never remove its existing cells. Examine only previously unserved
native skeleton endpoints. Straight cardinal tangent support for 0.20 m,
anchored structural evidence from both sides (same pre-existing exterior or
wall-shape mask used elsewhere, but not necessarily the same component),
two consecutive observed target-wall cells, open raster gap up to 1.0 m
measured to first hit. No route through an already drawn ray/skeleton, no
crossing already claimed rooms, no geometry outside the observed map,
no diagonal claims. All candidates see the frozen original Hough result.
No GT input or map identity enters the candidate. Thresholds frozen before
scoring. Lab D is a development case; check Lab F, Freiburg79, Office G and
authored maps before full corpus. Reject rollout on regression; no product
changes or retuning by reference labels.
