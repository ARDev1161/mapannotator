# MapAnnotator acceptance criteria

These are targets, not claims about the current build. Check each agreed
annotated map at its declared resolution, without changing reference labels to
fit an implementation result.

| Criterion | Target |
| --- | --- |
| Mean room IoU | At least 0.90 on each map; unmatched reference rooms count as zero |
| Individual room IoU | At least 0.75 on each reference room |
| Labelled free-space coverage | At least 0.98 on each map |
| Missing, wrongly merged or split rooms | Zero under the documented match/split definition |
| Overlapping masks | Zero |
| Repeatability | Identical segmentation and graph for the same inputs, ignoring arbitrary ID renumbering |

## Mandatory passage-graph gate

Use independently annotated room identities and physical portals on maps
with graph ground truth. Report missing expected connections and extra
connections separately; both counts must be zero. Match room IDs spatially
before comparing edges. If a required room cannot be matched, its incident
portals must not silently disappear from comparison. A portal must be
traversable in the original occupancy grid for the declared robot footprint /
clearance, and connect the intended rooms. Diagonal-only contact, a solid
wall, or a morphological wall extension is not evidence of a portal. A real
door below the declared passable width must remain blocked for that profile.

Add explicit positive/negative fixtures for open door, blocked door, solid
wall, diagonal-only contact and alternate routes; don't let an edge elsewhere
between the same rooms hide a missing required portal. Report predicted /
expected portal location and width where references exist. Report maps that
lack reliable annotated portals and footprint metadata as **not assessed**
for graph acceptance (including IPA labels that only provide separators).
They can still be assessed for room segmentation. Do not count absent ground
truth as a passing graph check.
