# Map Annotator

A tool for semantic segmentation of two-dimensional indoor maps, building zone
graphs, and generating PDDL problem descriptions for robot path-planning
experiments. It can run either as a command-line application or as a ROS 2 node
that consumes `nav_msgs/OccupancyGrid` messages.

## Features

- Map normalization, noise removal, and correction of occupied and free areas.
- Free-space segmentation based on normalized clearance.
- A zone adjacency graph in world coordinates, with rule-based semantic
  classification (`config/rules.yaml`).
- PDDL problem generation and color previews with graph overlays.
- A ROS 2 node that publishes PDDL, structured zone JSON, and optional
  segmentation previews.

The [optimization results](./docs/optimization-results.pdf) report compares the
pre-optimization main branch with v0.1.0 on 150 maps, including per-map CPU time
and peak resident memory.

## Usage

### Standalone CLI (without ROS 2)

On Ubuntu/Debian, install the build dependencies and compile the CLI:

```bash
sudo apt-get install build-essential cmake libopencv-dev libyaml-cpp-dev
git clone https://github.com/ARDev1161/mapannotator.git
cd mapannotator
cmake -S . -B build -DMAPANNOTATOR_BUILD_ROS2=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
MAPANNOTATOR_HEADLESS=1 ./build/mapannotator /path/to/map.pgm
```

Place the corresponding `map.yaml` next to the PGM. To pass additional
MapAnnotator parameters, provide a second, optional YAML file:

```bash
MAPANNOTATOR_HEADLESS=1 ./build/mapannotator /path/to/map.pgm /path/to/config.yaml
```

The CLI prints the generated PDDL problem and diagnostic information. A color
preview is enabled by default; set `diagnostics.overlay: false` to disable it.
Set `diagnostics.graph_files: true` to additionally generate graph files.

### Add MapAnnotator to a ROS 2 project

Build the package in the same colcon workspace as your robot's ROS 2 stack.
For a reproducible installation of the first release:

```bash
source /opt/ros/jazzy/setup.bash
mkdir -p ~/robot_ws/src
cd ~/robot_ws/src
git clone --branch v0.1.0 https://github.com/ARDev1161/mapannotator.git
cd ..
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select mapannotator --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
source install/setup.bash
```

MapAnnotator subscribes to the occupancy grid produced by SLAM Toolbox,
Nav2 map_server, or any compatible publisher. It processes the first map
immediately and subsequently processes the newest map no more than once every
10 seconds by default. Set `min_period_s:=0.0` to process every message.

```bash
export MAPANNOTATOR_HEADLESS=1
export MAPANNOTATOR_RULES_PATH="$(ros2 pkg prefix mapannotator)/share/mapannotator/config/rules.yaml"
ros2 run mapannotator mapannotator_ros2 --ros-args \
  -p map_topic:=/map \
  -p min_period_s:=10.0 \
  -p graph.min_passage_width_m:=0.4
```

The last parameter is an example for a circular robot 40 cm in diameter.
The default is 0.0 m (all observed openings are represented). It filters graph
edges by measured passage width; Nav2 remains responsible for validating
actual paths and robot footprints.

In your bringup package, add `<exec_depend>mapannotator</exec_depend>` to
`package.xml`. Include this node in a Python launch file (adjust the topic
names and width to your robot):

```python
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='mapannotator',
            executable='mapannotator_ros2',
            name='map_annotator_node',
            output='screen',
            additional_env={'MAPANNOTATOR_HEADLESS': '1'},
            parameters=[{
                'map_topic': '/map',
                'pddl_topic': '/pddl/map',
                'rc_agent_topic': '/mapannotator/rc_agent_zones',
                'segmentation_topic': '/mapannotator/segmentation',
                'min_period_s': 10.0,
                'graph.min_passage_width_m': 0.4,
                'diagnostics.overlay': False,
            }],
        ),
    ])
```

If your launch environment does not locate the installed rules automatically,
set `MAPANNOTATOR_RULES_PATH` as shown above or to your project's custom rules
file.

### ROS 2 topics

| Direction | Default topic | Message type | Contents |
|---|---|---|---|
| Input | `/map` | `nav_msgs/msg/OccupancyGrid` | 2D map, resolution, origin and occupancy values. |
| Output | `/pddl/map` | `std_msgs/msg/String` | Generated PDDL problem; connect to the planning stack through its problem adapter. |
| Output | `/mapannotator/rc_agent_zones` | `std_msgs/msg/String` | JSON object with a `zones` array containing IDs, types, centroids, metric contours and observed passages. Can be consumed directly by a UI or semantic-map component. |
| Output (optional) | `/mapannotator/segmentation` | `sensor_msgs/msg/Image` | RGB8 annotated map; enable with `diagnostics.overlay:=true`. Disabled by default. |
| Input (optional) | `/mapannotator/rc_agent_zones/rename` | `std_msgs/msg/String` | Rename a persistent zone while tracking is enabled; payload is three newline-separated fields: numeric ID, existing name, new name. |

The map subscription and both text outputs use reliable, transient-local QoS
with depth 1. The preview image uses depth 1 with ordinary volatile QoS.
The rename subscription uses depth 10. The rename path follows the configured
`rc_agent_topic`; renames require a writable tracking snapshot.
All four primary topic names can be overridden through the corresponding
parameters. The PDDL consumer must provide the matching domain and real
start/goal zone names as appropriate; MapAnnotator does not launch or execute
a PlanSys2 plan itself.

To inspect the outputs and optionally enable the preview:

```bash
ros2 topic echo /pddl/map --qos-durability transient_local --once
ros2 topic echo /mapannotator/rc_agent_zones --qos-durability transient_local --once
# Restart the node with -p diagnostics.overlay:=true to publish the RGB8 image.
```

See [Configuration](#configuration) for segmentation tuning and
[Stable zone IDs](#stable-zone-ids-experimental-mode) for persistence and
manual naming/classification.

## Architecture

![Pipeline architecture](./docs/architecture.png)

1. **Map input:** a PGM file with `map.yaml`, or a ROS 2 message.
2. **Preprocessing** (`preparing/`, `utils.hpp`): wall alignment, denoising,
   and morphology. Gray-island traversal uses horizontal runs instead of
   queuing every pixel.
3. **Segmentation:** normalized clearance, cores derived from the distance map,
   zone growth prioritized by minimum clearance along the path, merging small
   zones, and local secondary splitting of large zones. Separate, fully
   observed rectangular rooms are recovered from their free-space pixels.
   Zone masks are stored losslessly as row-ordered RLE intervals `[x0, x1)`
   in a common coordinate frame. Area, centroids, and overlays are computed
   directly from these intervals. Rasters are materialized only locally when
   OpenCV needs them for contour extraction or boundary filters.
4. **Graph construction** (`mapgraph/`): adjacency, pixel-to-world coordinate
   conversion, and rule-based classification (`ZoneClassifier`). Adjacency
   is computed directly from RLE intervals in two neighboring rows. Centroids
   are stored as coordinates rather than full-size matrices.
5. **Outputs** (`pddl/`, `visualization.hpp`, `ros2_node.cpp`): PDDL,
   visualization, and ROS 2 publication.

The CLI and ROS node link the same static `mapannotator_core` library.
`map_processing.cpp` orchestrates named clearance stages: seed cores, grow,
label unreached components, merge small zones, split large zones, and encode
RLE masks and centroids. Graph construction and overlay generation are kept in
their own translation units. `map_pipeline` shares map alignment, cropped
metadata/recovery and annotated overlays across both input adapters. The PGM
and OccupancyGrid adapters retain their respective unknown-cell conventions,
defaults, ownership and tracking erosion; map metadata is passed explicitly
rather than held in mutable file-scope state.

## Semantic processing sequence

![Semantic processing steps](./docs/semantic_actions.png)

1. Read the map and metadata (`map.yaml` → `MapInfo`).
2. Align the map and detect dominant walls (`MapPreprocessing::mapAlign`).
3. Denoise and crop the map (`generateDenoisedAlone`).
4. Compute Euclidean distances to obstacles.
5. Identify cores and perform initial clearance-based growth.
6. Merge small zones, split large zones locally, and compute centroids.
7. Build the adjacency graph and convert coordinates to metric space.
8. Classify zones using semantic rules (`ZoneClassifier`, `config/rules.yaml`).
9. Generate PDDL and visualizations (`PDDLGenerator`, `renderZonesOverlay`).

## Segmentation mode

The only supported algorithm is `clearance`.
The legacy Gaussian implementation is preserved for research reproducibility in
the [archive/gaussian-legacy branch](https://github.com/ARDev1161/mapannotator/tree/archive/gaussian-legacy)
at commit [4474c71](https://github.com/ARDev1161/mapannotator/commit/4474c71af5b5a96f41c305f9cf715249c2866d3c).
It is not an exact implementation of the paper by Sharif et al.

Remove `MAPANNOTATOR_METHOD=gaussian` or replace it with `clearance`.
For ROS 2, use `segmentation.method: clearance`. Legacy algorithm names
are now rejected with an explanatory diagnostic instead of silently selecting
another algorithm. The parameters `segmentation.max_iter`,
`segmentation.sigma_step`, and `segmentation.threshold` no longer apply.
The contour-recovery parameters `seed_clearance_m` and `seed_clearance_px`
remain supported.

The historical [comparison with the paper](docs/comparison_2303_vs_mapannotator.md)
describes an earlier implementation, not the current production algorithm.

## Metric geometry and observed openings

Zone area and digital perimeter (including holes) are measured directly from
the final RLE labels at the actual map resolution. Closed metric cell-edge rings
represent exterior boundaries, holes and disconnected islands; aspect ratio
comes from the oriented bounding rectangle rather than an axis-aligned box.
No segmentation or persistent ID is modified by graph geometry.

A passage must have a shared cell face, with original observations free on both
sides (PGM intensity ≥250 or ROS occupancy exactly 0). Unknown cells cannot
create graph edges. Distinct connected openings between the same two zones
remain distinct even if their widths are equal. Width is a conservative sampled
local crossing diameter, bounded by the endpoint span and measured against
original blocked cell squares using compact observed-free row runs or a
bit-packed fallback. It is not a guarantee of a navigable route throughout a
zone or collision-free motion for arbitrary robot footprints; Nav2 still
validates the actual path.

Set `graph.min_passage_width_m` in ROS 2 or in CLI YAML under `graph:` to omit
openings narrower than a circular footprint diameter. Default 0 measures every
observed opening without assuming a robot size. CLI also accepts existing
`robot.diameter` or twice `robot.radius` as a fallback graph setting.

The RC Agent JSON retains its existing `chain_code` (largest external contour)
and `passages: [{to_id, chain_code}]` shape. Each passage now describes the
actual opening in metric world coordinates, not a centroid-to-centroid line.
Additive fields `width_m`, `area_m2`, `perimeter_m` and
`contours: [{is_hole, chain_code}]` expose the full geometry. Existing clients
ignore unknown fields; displaying all rings over protobuf requires a compatible
consumer schema extension.

## Dependencies

The application depends on [OpenCV](https://opencv.org/) and
[yaml-cpp](https://github.com/jbeder/yaml-cpp). On Debian/Ubuntu systems they can
be installed with:

```bash
sudo apt-get install libopencv-dev libyaml-cpp-dev
```

## Building

```bash
mkdir build
cd build
cmake ..
make
```

If CMake cannot find OpenCV or yaml-cpp, make sure the development packages are
installed and that the libraries are discoverable via `CMAKE_PREFIX_PATH` or the
`OpenCV_DIR`/`YAML_CPP_DIR` variables.

## Configuration

- `map.yaml` — the standard SLAM/`map_server` metadata file, which provides
  the origin, `resolution`, and rotation angle. These values are stored in
  `MapInfo` and used when converting pixels to world coordinates.
- `config/rules.yaml` — the zone-type hierarchy and prioritized classification
  rules. Available features include area `A`, aspect ratio `AR`, circularity
  `C`, neighbor count `N`, passage-width statistics `w_min` and `w_avg`, and
  others. Oriented length/width `L`/`W` (metres), count of distinct
  openings `D`, and portal-centre spread `S`/`T` along/across the major
  rectangle axis and third-largest adjacent space ratio `B` distinguish
  structural zone types without extra masks. Hall inference requires several
  substantial adjacent zones; tiny fragments alone are not sufficient.
  Passage width is not the room width; no observed opening cannot qualify
  as a doorway. Default rules classify structural roles and leave ambiguous
  rooms generic: kitchens, bedrooms, utilities, stairs and elevators are
  not identifiable reliably from a 2D occupancy grid alone. Their type IDs
  and manual annotations are retained. Named rule predicates are evaluated
  as dependencies independent of priority; cycles are rejected on load.
  This file determines the semantic information used in PDDL and visualization.
- `ros2_node.cpp` exposes parameters that can be set using
  `ros2 run ... --ros-args -p <name>:=<value>`:
  - `map_topic`, `pddl_topic`, `rc_agent_topic`, `segmentation_topic`,
    `min_period_s`;
  - `diagnostics.overlay` (disabled by default in ROS 2), `diagnostics.graph_files`;
  - `denoise.rank_binary_threshold`, `denoise.comp_out_min_area_m2`,
    `denoise.comp_in_min_area_m2`;
  - `dilate.kernel_size`, `dilate.iterations`;
  - `alignment.enable`;
  - `segmentation.method` — only `clearance`;
  - `segmentation.clearance_cut_ratio`, `segmentation.clearance_window_m`,
    `segmentation.min_core_area_m2`, `segmentation.min_zone_area_m2`,
    `segmentation.split_min_area_m2`, `segmentation.split_window_m`,
    `segmentation.split_min_part_m2`;
  - `segmentation.seed_clearance_m` (or `seed_clearance_px`) — minimum
    clearance for recovery of fully observed enclosed areas. The CLI also
    supports `robot.radius`/`robot.diameter`. This is not a general
    traversability check for every zone.
  - `start_zone`, `goal_zone` — names used in the generated PDDL.

## Directory structure

```text
.
├── CMakeLists.txt          # CLI and ROS 2 build configuration
├── config/                 # zone classification rules (rules.yaml)
├── docs/                   # pipeline and architecture comparison diagrams
├── mapgraph/               # zone graph data structures and DOT/PNG exporters
├── pddl/                   # PDDL generation (PDDLGenerator)
├── preparing/              # map preprocessing
├── scripts/                # helper tools (batch_segment.py)
├── segmentation/           # free-space segmentation
├── test_maps/              # maps for debugging and benchmarking
├── thirdparty/             # external dependencies (exprtk.hpp)
├── utils.hpp               # common utilities
├── visualization.hpp       # color overlays
├── ros2_node.cpp           # ROS 2 node entry point
├── main.cpp                # CLI entry point
├── default.yml             # minimal default configuration
├── batch_results*/         # batch output (gitignored)
└── build/                  # build artifacts (gitignored)
```

Key directories:

- `segmentation/` — seed detection, region growth, and classification algorithms.
- `mapgraph/` — zone graph model, coordinate conversion, and DOT export.
- `pddl/` — text generators for planning problems based on the zone graph.
- `config/` — an example rules configuration (`rules.yaml`), which can be
  adapted to custom zone types.
- `docs/` — visual material and diagrams referenced above.
- `scripts/` — offline tools such as `batch_segment.py`, which runs the
  segmenter against maps in `test_maps`.
- `test_maps/` — reference maps; the batch tool preserves their subdirectory
  structure in `batch_results`.

### Batch processing without ROS 2

ROS 2 is not required for testing. After building the CLI
(`build/mapannotator`), run it against all PGM files in the `test_maps`
directory, including nested subdirectories:

```bash
python scripts/batch_segment.py \
    --binary build/mapannotator \
    --maps-dir test_maps \
    --output-dir batch_results \
    --clean-artifacts
```

For each map, the script saves stdout and stderr, extracts the PDDL, copies
`segmentation_overlay.png` and any explicitly enabled graph artifacts, and creates
a YAML summary. The `test_maps` directory hierarchy is preserved in
`batch_results`. A neighboring `map.yaml`/`map.yml`, or a YAML file with the
same basename as the PGM, is used automatically. If no such file exists, the
script uses `default.yml`. Specify a custom configuration with
`--config path/to/custom.yml`.

## License

This project is distributed under the terms of the MIT license. See
[LICENSE](LICENSE) for details.

## Map behavior and compatibility

### Unknown areas in the visualization

When enabled, `segmentation_overlay.png` and the ROS image topic
`/mapannotator/segmentation` preserve unknown cells as neutral gray (205),
even when a zone fill or graph edge is drawn over them. PGM images use the
exact value 205, while `OccupancyGrid` messages use the original value `-1`.
The mask is transformed without interpolation when rotating the image and is
shifted together with cropping. When an expanded map is published again, its
new observations are used rather than an accumulated mask. This changes only
the visualization: room labels, obstacles, PDDL, and the existing contours
provided to rc_agent remain unchanged.

After orientation correction and cropping, contour and centroid coordinates
are projected back into the map's original metric frame. Image rotation is
accounted for around its center, and the ROI offset is expressed in the
original map coordinates.

If the ordinary search finds no seeds, one fallback seed is allowed for a
fully observed rectangular room with observed walls. This exception does not
apply to rotated frames, unknown boundaries, or maps with another observed
free-space region outside the crop.

### Completely observed disconnected rooms

When the normal pipeline finds no room seeds, an unrotated map made
entirely of separate rectangular rooms can recover regions outside the
largest-contour crop. This fallback requires a measured occupied rim around
each room and retains the existing area and clearance limits. Unknown cells
cannot serve as supporting wall evidence. The original filter and wall
extension rules are unchanged, and existing seeded maps take the usual path.

## Stable zone IDs (experimental mode)

The default behavior is unchanged. To enable tracking, add the following block
to the CLI configuration file (the second argument, after the PGM):

```yaml
tracking:
  enabled: true
  map_id: beerbot-lab-floor1
  path: /tmp/beerbot-lab.zones.json
```

For ROS 2, pass the same parameters when starting the node:

```bash
MAPANNOTATOR_HEADLESS=1 ros2 run mapannotator mapannotator_ros2 --ros-args \
  -p tracking.enabled:=true \
  -p tracking.map_id:=beerbot-lab-floor1 \
  -p tracking.path:=/tmp/beerbot-lab.zones.json
```

For persistent storage, choose a writable directory near the map. Each map
must have its own file and stable identifier. Only one process should use a
given file. When changing rooms or coordinate frames, restart the node with
a different pair of parameters. If the `map_id` does not match or reading the
file fails, processing stops rather than overwriting the file.

The compact snapshot format (version 2) stores both the current footprint and
its history as exact run-length encoded vertical cell intervals. Version 1
snapshots can still be read and are migrated on the next successful save,
preserving IDs, cells, types, and manual annotations. A one-time
`<path>.v1.bak` copy is kept for rollback: older versions of MapAnnotator
cannot read a version 2 snapshot. The existing JSON metadata remains editable.

### What changes

- Before graph construction, local labels are replaced by persistent IDs.
  PDDL uses identifiers such as `zone_12`, class membership is represented
  by a separate predicate, and connections are published in both directions.
  If you specify `start_zone` and `goal_zone`, use the new names. The default
  placeholder values do not change.
- In `/mapannotator/rc_agent_zones`, the `id` field corresponds to the PDDL
  numeric ID. To annotate manually, stop the node, edit `name` and/or
  `manual_type` in the appropriate JSON entry, then restart the node. For
  example, `"name":"Kitchen","manual_type":"Room.Kitchenette"`. Type paths
  from `config/rules.yaml` are accepted. An empty string removes the manual
  assignment. The display name does not change the PDDL symbol.
- Publishing the same grid again with a new timestamp uses the in-memory
  ROS 2 cache. After restarting, segmentation runs again and obtains IDs
  from the snapshot. A change to any grid value triggers recomputation.
- Changing a previously known automatically assigned type requires three
  confirmations. In CLI mode, each invocation counts as a separate observation.

### How matching works

A fingerprint contains cells from a 15 cm world-coordinate grid and up to 24
spatially separated local maxima of the distance map with at least 20 cm
clearance. Radii are measured in meters before free space is split by
artificial boundaries. The Hungarian algorithm matches peaks by distance and
radius ratio, then matches zones using a weighted combination of peak
similarity (35%) and the Dice coefficient (65%). If no peaks are available,
only overlap is used. For zones with at least four cells, matches with IoU
above 0.5 receive priority when assigning IDs, especially exact matches.

The first fingerprint and two additional distinct previous fingerprints are
stored as grid runs in the `history` field. Snapshots without this field
remain readable. History is bounded per ID. The weights are preliminary.

If segmentation returns no zones or loses an isolated room, boundaries are
checked against the original unrotated map. Up to 16 rectangular rooms can
be recovered when their walls are fully observed and the inner rim is free,
provided that obstacles occupy no more than 10% of the room area. Masks
exclude obstacles. Other configurations use ordinary segmentation.

The JSON states are `active`, `merged`, and `missing`. When a merge is
detected, the previous fingerprints of both zones are retained. IDs of
missing zones are not reused for new zones. History is not yet cleaned up
automatically. Snapshots store matching fingerprints; exact current contours
are available in the ROS 2 message. Completely non-overlapping zones are
not matched. Major deformations after loop closure and splitting open halls
require further validation on recorded SLAM data.

### Testing

```bash
cmake -S . -B build -DMAPANNOTATOR_BUILD_ROS2=OFF -DBUILD_TESTING=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

A separate tracker stress test runs without OpenCV and covers 120 synthetic
zones with random missing cells, boundary shifts, peak loss, and shuffled
labels:

```bash
g++ -std=c++17 -O2 tracking/tracker.cpp tests/tracking_stress.cpp -o /tmp/tracking_stress
/tmp/tracking_stress
```

## Optional zone filters

Filters run after segmentation and are independent of the segmentation method.
Each filter receives the zone mask and input-map masks (observed free space and
unknown cells) in the zone coordinate frame, then decides whether to keep the
zone. Rejected zones are excluded from the graph, tracking, PDDL, and rc_agent
message. All filters are disabled by default.

| Filter | Removes | Parameters (defaults) |
|---|---|---|
| `unknown_fringe` | Narrow strips whose boundary is mostly unknown, such as LiDAR rays through doors and windows into unexplored areas | `max_unknown_border` 0.4, `min_p90_clearance_m` 0.75 |
| `min_clearance` | Zones that contain no cell with the required clearance (the robot does not fit) | `min_clearance_m` 0.25 |

CLI: use the `zone_filters` block in the YAML configuration (see `default.yml`).
For ROS 2, use `-p "zone_filters.enabled:=[unknown_fringe,min_clearance]"` and,
for example, `-p zone_filters.unknown_fringe.max_unknown_border:=0.4`.
The reason for each removal is logged.

To add a new filter, derive a class from `zone_filters::ZoneFilter` and add it
to `registry()` in `zone_filters/zone_filters.cpp`. No segmentation changes
are required.

### Low-resource headless build

For an onboard computer, OpenCV can be built without Qt/GTK, GDAL, DICOM, or
unused codecs. The standard desktop build is unchanged. The following example
uses OpenCV 4.10.0; the source tree for the official tag must be available
locally.

    sh scripts/build_minimal_opencv.sh /path/to/opencv /path/to/opencv-build /path/to/opencv-install
    cmake -S . -B build-embedded -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DMAPANNOTATOR_BUILD_ROS2=OFF -DOpenCV_DIR=/path/to/opencv-install/lib/cmake/opencv4
    cmake --build build-embedded --parallel
    MAPANNOTATOR_HEADLESS=1 ./build-embedded/mapannotator map.pgm default.yml

For ROS 2, enable `MAPANNOTATOR_BUILD_ROS2` (or use a corresponding OpenCV
build in Yocto/colcon). Tests comparing skeletonization results require the
additional `ximgproc` module; production binaries do not.

The standalone files `graph.dot` and `graph_preview.png` are **disabled by
default**. Enable them using `diagnostics.graph_files: true` in the CLI
configuration or the ROS 2 parameter of the same name. The internal
connectivity graph is always constructed; segmentation, PDDL, the semantic
graph, and the published image are unchanged by this diagnostic setting.

The color overlay is a separate diagnostic output. For ROS 2 it defaults to
off: the node does not allocate or cache an RGB image or publish the
segmentation image topic. PDDL and the semantic zone topic are unaffected.
Enable the original full-resolution image for ROSboard with
`--ros-args -p diagnostics.overlay:=true`. The image queue has depth one,
so older preview frames do not accumulate. The standalone CLI retains its
usual PNG by default; set `diagnostics: {overlay: false}` for memory-only
processing or large maps. No diagnostic image is required for segmentation.


### Adaptive working labels and occupancy mask

During clearance growth, normal-size maps use contiguous labels. For maps
with at least 16,777,216 cells, the node automatically uses a lossless
blockwise run-length label store: untouched blocks require only an index,
active blocks may use dense 16-bit labels, and completed blocks are
compressed into constant/RLE intervals. The priority queue still compares
the original per-pixel path clearance, depth, zone ID, and pixel index.
A capacity overflow falls back to the exact 32-bit implementation. For the
large-map label store, the indexed frontier uses a four-child heap with the
same total priority order. Ordinary dense maps (at most 2^24 cells) use
a monotone radix frontier with one indexed entry per pending pixel:
the lossless 64-bit key orders path clearance and depth, while zone ID
and pixel index resolve competing offers. Equal-key groups are finalized
together only when every child must have a strictly lower priority.
At extreme floating-point path lengths where that property is not guaranteed,
the bucket uses the original canonical binary-heap tie order. No additional
map-sized raster is needed. All radix buckets draw from a shared reusable
block pool, rather than independently growing per-priority allocations.
Larger dense maps retain the original heap.
For benchmarking or deployment, set `MAPANNOTATOR_HYBRID_LABELS=1` to force
the hybrid store or `MAPANNOTATOR_HYBRID_LABELS=0` to keep the contiguous path.

For very large hybrid rasters (at least 128 Mi cells), a grouped frontier
stores the exact clearance/depth key once per group and compact pixel entries.
Canonical label/index offer order and the exceptional floating-point tie heap
preserve the same segmentation. Smaller maps retain their current frontier.
Set `MAPANNOTATOR_GROUPED_QUEUE=0` to disable or `=1` to force this queue on
the hybrid store for controlled testing.

Secondary splitting tests its seed components via bounded halo windows
before materializing a large zone mask. In the standalone headless CLI,
when diagnostic overlay, zone filters and tracking are all disabled,
a large working occupancy raster is also packed into one bit per cell
after the exact distance transform; the owned dense raster is then freed.
The ROS path uses the same packed rank when tracking, filters and overlay
are disabled. It reads directly from the immutable incoming OccupancyGrid
for detached-room unknown-cell checks rather than allocating a second
full-size mask. The map topic, PDDL and semantic zone format are unchanged.

For large preprocessing maps, run components can prove the same dominant
external contour using a strict lower bound from fully foreground 2×2 pixel
squares and upper bounds from the other component bounding boxes.
When this proves a unique winner, cropping uses its exact bounding box
without raster copies; ambiguous cases use the original contour selection.
For large mixed grayscale CLI inputs with diagnostics, tracking and filters
disabled and no rotation, a bounded exact row-run source can preserve the
original pixels while their owned buffer is reused for unknown-cell
dissolution. Fragmented sources retain the original path.
The binary threshold can also reuse owned preprocessing storage when gray
island removal cannot change the result. Area filtering modifies the owned
mask via component runs, preserving original wall provenance and the exact
shape checks without another full output raster.

### Compact distance field

The precise Euclidean distance field uses 128 by 128 storage tiles.
Each tile stores a constant, an exact 8-bit or 16-bit squared-distance
raster, a byte-indexed dictionary of at most 256 exact local distances,
or exact float32 values when a narrower representation cannot
reproduce the original. The integer forms decode through a square-root
lookup table without changing the original float value. Regular integer or
dictionary tiles can additionally encode each 8-by-8 micro-tile as a
constant, a horizontal or vertical value sequence, or its full raster.
The representation is selected only if it reduces payload by at least 15%;
all lookups and materialization retain the original exact distance. Fixed-axis
rows decode in contiguous micro-tile spans. Integer core dilation uses a
precomputed all-one/zero mask to apply the same wall constraint by bitwise
AND, and fully occupied core tiles skip dilation. The original halo is
retained for all free cells while occupied-only outer margins are omitted
from the dilation window.

For larger maps, the EDT is computed in windows with adaptive halos:
a window is accepted only when every distance in its core is no greater
than the distance to the nearest omitted pixel. The maximum-filter
stage uses the exact halo implied by the structuring element and the
number of iterations. Squared-distance maxima preserve their order;
the original floating-point clearance threshold is applied after decoding.
This does not introduce independent segmentation at tile boundaries. On maps with at least 16 million cells, an exact integer lower-envelope
transform can compute squared Euclidean distances directly for compatible
platforms. Its vertical pass uses saturated 16-bit nearest-wall distances
in both directions before the exact integer lower envelope. The original
OpenCV transform remains the fallback for unsupported
ranges/geometry or rounding; after a failed integer attempt the remainder
of the field uses the original transform. Small maps retain the original
OpenCV path.

Normal-size maps use dense growth labels; large maps can use the adaptive
label store described above. Input storage and working allocation still
depend on map dimensions and structure.

The pipeline shares read-only raster views when alignment is disabled or
the transformation is an identity, and uses an ROI view before the
independent gray-island output. Debug-only raster copies are not allocated
in the production CLI. Zone visualization uses a single BGR output buffer;
the ROS node renders into its image message's storage and swaps channels
in place before publication. The published RGB pixels are unchanged.
