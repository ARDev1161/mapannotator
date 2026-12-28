# Comparison of Map Annotator and Sharif et al. (arXiv:2303.13798)

> Historical material about the earlier implementation, not a description of the production Clearance algorithm. The legacy Gaussian implementation is preserved in the [archive/gaussian-legacy branch](https://github.com/ARDev1161/mapannotator/tree/archive/gaussian-legacy).

## Goals and context

| Feature | Map Annotator (legacy implementation) | Sharif et al., 2023 |
| --- | --- | --- |
| Primary goal | Semantic map segmentation, zone graph construction, PDDL generation, and ROS 2 publication | Fast and robust geometric map segmentation for cleaning robots and benchmarks |
| Input | PGM + `map.yaml` or ROS 2 `OccupancyGrid` | SLAM occupancy grid (PGM/PNG) |
| Output | Structured zone graph, zone classes (`config/rules.yaml`), PDDL, and visualization | Labeled segmentation map and adjacency graph after heuristic merging |
| Intended integration | Planners, navigation, ROS 2 stacks | Embedded Neato algorithms and research comparisons |

## Pipeline architecture

### Map Annotator (legacy Gaussian)

1. **Preprocessing** (`preparing/mappreprocessing.hpp`, `utils.hpp`).
   - Alignment (`MapPreprocessing::mapAlign`), denoising (`generateDenoisedAlone`), and morphological operations (`erodeBinary`/`dilateBinary`).
   - Use `map.yaml` to populate `MapInfo` and establish pixel-to-world coordinate conversions (`utils.hpp`).
2. **Segmentation** (`map_processing.cpp`).
   - `segmentByGaussianThreshold` iteratively applies Gaussian filtering and threshold segmentation to free pixels, while **preserving the original centroids** from `LabelMapping` and refining zones with `attachPixelsToNearestZone`, `mergeLonelyFreeAreas`, and `keepCentroidComponent`.
   - `labelsOut` is produced in two places, depending on the algorithm branch. When `useDownsampleSeeds` is enabled, centroids and masks are derived from the downsampled seeds and passed directly to `buildLabelsFromZones` (the legacy loop is not used). If seeds are absent or disabled, the legacy loop (Gaussian + threshold + `extractIsolatedZones`) runs first, and the final masks are then converted using `buildLabelsFromZones`.
   - The algorithm processes binarized free space, emphasizing obstacle contour preservation through `wallMask`.
3. **Zone graph** (`mapgraph/`).
   - `buildGraph` computes adjacency from pixel masks, converts centroids to world coordinates (`pixelToWorld`), creates a `ZoneGraph`, runs `ZoneClassifier` using `config/rules.yaml`, and saves DOT/PNG artifacts.
4. **Semantic output**.
   - `PDDLGenerator` creates domain-independent `:objects`, `:init`, and `:goal` blocks.
   - The ROS 2 node (`ros2_node.cpp`) subscribes to `/map` and publishes PDDL and visualization.
5. **Configuration**.
   - YAML parameters for classification rules and ROS 2 parameters for segmentation thresholds, topic names, and other settings.

### Sharif et al. (Down-sampling based 2D FPS)

1. **Preprocessing** (Section III-A).
   - Binarization, removal of small components, map alignment using Hough lines, and the Meijering ridge filter.
2. **Seed generation via down-sampling** (Section III-B).
   - Iterative Gaussian filtering with increasing σ ≥ 1 and a threshold of 0.95, saving a seed map at every iteration.
   - Track seed birth/death events as regions split, retaining only leaves of the seed graph.
3. **Over-segmentation** (Section III-C).
   - Superimposed leaf seeds serve as markers for watershed segmentation on a Meijering ridge map, preserving boundaries.
4. **Merging** (Section III-D).
   - Build the adjacency graph and apply three heuristics: remove small leaves, merge with the neighbor sharing the longest boundary, and combine regions along long boundaries (>3 m).
5. **Evaluation** (Section IV-A).
   - A suite of metrics (recall/precision from [4], completeness/homogeneity, AMI/NMI, IoU, and under-painting). No semantic layer is added to the segmentation.

## Similarities

- **Classical computer-vision pipelines.** Both systems use Gaussian filtering, binarization, morphology, and map simplification without learning.
- **Map alignment.** Both approaches include dominant-direction detection (Hough transform) and orthogonal map alignment.
- **Multi-pass processing.** The legacy Map Annotator segments iteratively over σ and refines the zones afterward; the paper uses a sequence of seed maps followed by post-processing.
- **Graph representation of segments.** Both systems construct adjacency graphs for subsequent processing (merging in the paper, classification and PDDL in Map Annotator).

## Key differences and assessment

| Aspect | Map Annotator (legacy) | Sharif et al. | Assessment |
| --- | --- | --- | --- |
| **Segmentation algorithm** | Iterative free-space thresholds followed by attachment of pixels to the nearest zone; no watershed | Watershed on superimposed leaf seeds with explicit topological birth/death tracking | Sharif et al. emphasize correct seed tracking, while Map Annotator emphasizes centroid preservation and mask refinement |
| **Obstacle handling** | An explicit `wallMask` excludes obstacles after wall extension | Obstacles handled through binarization and small-component removal, then processed together in one channel | The wall mask lets Map Annotator draw the graph across passages and provide PDDL information separately, but requires careful selection of dilation parameters |
| **Semantics** | `ZoneClassifier` (type hierarchy, area/width/neighborhood features), `PDDLGenerator`, and ROS 2 integration | Geometric segmentation plus basic graph statistics and quality metrics, without semantic classes | Map Annotator targets autonomous planning; Sharif et al. focus on basic map partitioning |
| **Configuration and extensibility** | YAML/ROS parameters, modular architecture (segmentation, graph, PDDL), and CLI or ROS 2 operation | Monolithic Python/CV pipeline with parameters embedded in scripts or code; no ROS or planner integration | Map Annotator is easier to integrate into a robot stack but is more complex to configure |
| **Evaluation and validation** | The historical implementation has no integrated quality metrics; visual debugging and PDDL/DOT output | Detailed benchmark comparison using [4] and analysis of 11 metrics | The paper is stronger in formal evaluation; Map Annotator requires its own tests |
| **Performance** | Mixed C++ pipeline with substantial but optimized OpenCV processing and online ROS 2 operation | Focus on speed through filtering and watershed; reported mean CPU time of approximately 10 s | The legacy Map Annotator pipeline includes more processing (classification and graph construction) and may cost more, but produces additional planning artifacts |
| **Outputs** | `graph.dot`, `graph_preview.png`, PDDL, ROS topics | Labeled maps and quality statistics | Map Annotator's additional formats simplify planner integration |

## Advantages of the legacy Map Annotator approach relative to Sharif et al.

1. **Semantics and planning** — `config/rules.yaml`, `ZoneClassifier`, and `PDDLGenerator` make it possible to link the map directly to planning tasks, such as goal rooms and start zones, which the paper does not address.
2. **ROS 2 compatibility** — `ros2_node.cpp` allows the pipeline to operate as a streaming component in a robot, whereas the paper targets offline processing.
3. **Wall handling** — an explicit obstacle mask and visualization make the output interpretable by operators and route-planning algorithms.
4. **Centroid stability** — `keepCentroidComponent`, `attachPixelsToNearestZone`, and `mergeLonelyFreeAreas` reduce the risk of segment drift in complex geometries.
5. **Transparent configuration** — parameters such as the erosion kernel, sigma step, and thresholds are configurable through YAML/ROS, making operation easier.

## Advantages of the Sharif et al. approach

1. **Explicit seed birth/death tracking** — tracking each seed's lifecycle and retaining only leaves reduces over-segmentation risk.
2. **Watershed on ridges** — the Meijering filter used for boundary detection improves correspondence to corridors and walls in noisy maps.
3. **Concise merging** — three simple area and boundary heuristics provide reproducible results without complex pixel-attachment procedures.
4. **Detailed quality metrics** — tables containing recall, precision, AMI, and NMI, along with discussion of under-painting, help compare algorithms objectively.
5. **Public benchmarks** — the authors evaluate their method on Bormann et al.'s datasets and real Neato maps, making results easier to compare.

## Weaknesses

- **Legacy Map Annotator:** no integrated quality assessment, relatively complex configuration, and dependence on `map.yaml` and manually defined rules can limit portability. Segmentation without watershed provides less direct control over narrow-corridor geometry.
- **Sharif et al.:** no semantic, ROS, or planning outputs; sensitivity to σ and the 0.95 threshold; area-based heuristics can misclassify open spaces; the code targets offline batch processing.

## Conclusions and historical recommendations

- For **semantic annotation** for planning, the legacy Map Annotator approach extended the ideas in the paper by adding classification, a zone graph, PDDL, and online operation.
- For **offline segmentation with reproducible metrics**, the method of Sharif et al. is a useful baseline and can be used to calibrate Map Annotator parameters (for example, a σ sweep, seed birth/death tracking, and metrics such as V-score and AMI).
- The earlier suggested direction was to adapt the paper's superimposed leaf seeds and watershed graph in `segmentByGaussianThreshold` to reduce over-segmentation of long corridors, and to add completeness/homogeneity measures for automated validation. This is a historical recommendation, not a description of the current production Clearance pipeline.
