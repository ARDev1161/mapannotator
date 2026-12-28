# Behavior-preserving core refactoring

Approved scope: simplify and clean up MapAnnotator; pause CPU/RAM optimization.
Use commit 7a097ab as the baseline. Prefer small independent refactors rather
than rewriting the algorithm or replacing its data representations.

1. Remove demonstrably unused configuration/helpers and committed bytecode;
   retain the old wall extension as a separately identified legacy module.
2. Build common native code once per configuration and link the CLI, ROS node,
   and applicable tests against it. Trigger relevant checks on main.
3. Extract normalized-clearance stages without reordering operations.
4. Consolidate common CLI/ROS pipeline operations, keeping their distinct
   input conventions, defaults, diagnostic and ownership semantics; eliminate
   mutable file-scope map metadata.

Alternatives: wholesale redesign would put established segmentation and memory
behavior at risk; isolated local cleanup alone would leave the duplicated
pipeline and build structure. Incremental extraction provides reviewable changes.

Acceptance: byte-equal masks, graph, PDDL, overlay and tracking state for the
150-map and 40-frame corpora, including forced packed/hybrid modes; native x86,
ROS Jazzy and ARM64 tests; CPU and memory regression guards, no new dependencies.
No new segmentation behavior, public ROS/CLI changes, or main merge without approval.
