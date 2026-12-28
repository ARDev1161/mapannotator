# Geometric zone classification implementation plan

**Goal:** Improve structural classification without modifying map segmentation.
**Architecture:** Extend computed RLE graph statistics with oriented box
dimensions and portal dispersion, then update prioritized rules.
**Spec:** ../specs/2026-12-28-geometric-zone-classification-design.md

- Write and run failing C++ classifier/graph tests on authored shapes, including
  isolated room, wide elongated office, narrow connector, door vestibule,
  corridor, warehouse and ambiguous small room; test rotated portal spread.
- Add dimensions/major-axis projection to RLE metric geometry and ZoneNode.
  Feed L/W/D/S/T/B into ZoneClassifier's existing expression variables.
- Repair unreachable narrow connector rule, require physical openings for door
  area, classify structural types only; preserve old IDs and manual types.
- Run native tests; evaluate labelled authored layouts and 150-map exact label,
  centroid and edge parity; measure resource delta, document limitations.
