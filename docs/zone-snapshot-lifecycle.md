# Zone snapshot lifecycle

MapAnnotator publishes an explicit empty list when processing produces no
zones. Silence would retain the previous result in rc_agent and AmurCore.
The existing JSON and protobuf formats already represent empty snapshots;
this change does not alter room masks, graph construction, or ROS topics.

Map and zone sequence counters refer to independent streams. Neither associates
zones with the exact occupancy grid they were computed from. Empty snapshots
reset the previous zone list but do not solve stale nonempty results across
reordered map updates. Exact source provenance remains a separate change.
