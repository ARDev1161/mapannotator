# Core Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Remove inactive code and simplify the build before extracting stages.
**Architecture:** Preserve the two entry points and all algorithm implementations.
Use one static core target, keep legacy wall extension source independently testable.
**Tech Stack:** C++17, OpenCV, yaml-cpp, CMake, ROS 2 Jazzy, Python corpus tests.
**Spec:** docs/superpowers/specs/2026-12-28-core-refactoring-design.md

## Global Constraints
No algorithm changes, no new dependencies, exact output parity, portable x86/ARM,
no meaningful CPU/RSS regression, no unapproved main merge.

## Review Focus
- Config cleanup must retain active ROS erosion parameters.
- Legacy wall extension stays available but distinct from the active pipeline.
- Static library must link test, CLI and ROS entry points with the same definitions.
- All main PRs must be covered, including changes to headers and build scripts.
- Debug and diagnostic behavior, tracking state, forced packed/hybrid parity preserved.

## Task 1: eliminate stale configuration and generated files
- [x] Before editing, use reference search and existing corpus to establish baseline.
- [x] Remove unused Gaussian-era config structs; remove committed Python bytecode and ignore generated cache.
- [x] Remove only helper functions with no call sites; leave legacy wall-extension functions and tests.
- [x] Verify all before/after artifact equality.

## Task 2: common CMake target and CI
- [x] Establish repeated sources in CMake targets; verify each core translation unit appears once in the new compile database.
- [x] Add mapannotator_core static library with common sources; link CLI/ROS and relevant tests.
- [x] Retain existing target names, CLI executable name and install behavior.
- [x] Test stage 1 and 2 common configurations and main PR triggers.
- [ ] Complete hosted x86 / ROS / ARM64 parity checks for the final revision.
- [x] Verify corpus and performance guards; publish one reviewable PR (#48).

## Later stages
- [x] Extract clearance stages with exact same data and iteration order.
- [x] Move map metadata to local scope, pass explicitly to serializers and pipeline.
- [x] Consolidate shared alignment, geometry/recovery and overlay stages; preserve adapter-specific input and memory ownership.
- [ ] Verify the final ROS outputs against the base commit in CI.
