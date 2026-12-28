# Geometric zone classification
Improve the type assigned after segmentation, without altering segmentation,
graph connectivity, stable IDs or existing type IDs/manual annotations.
Use existing oriented RLE geometry and observed portals: oriented length and
width, count of distinct portal openings, and their longitudinal/transverse
spread and the area ratio of the third-largest adjacent space. Hall inference
requires multiple substantial neighbours, not furniture fragments. An
unambiguous dead-end corridor may have a single nearly full-width opening.
No full-size masks, additional raster passes or new dependencies.
Prefer broad structural classes over unsupported functional guesses.
Kitchen/bedroom/office/sanitary/stair/elevator require other evidence;
retain their registered IDs and ability to set them manually.
Alternatives: a learned geometric classifier requires independently labelled
training and held-out data; object-based semantic fusion belongs in semantic_map
later. Start with interpretable metric rules and explicit ambiguous fallbacks.
Evaluate independent authored synthetic types, report matched and unmatched
references separately, all 150 segmentation/ID/graph regressions and overhead.
No merge to main until the candidate is reviewed.
