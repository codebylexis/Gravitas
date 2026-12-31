# Barnes-Hut GPU Implementation

This document explains how the fully GPU Barnes-Hut solver (v7) builds and traverses the octree each frame entirely on the GPU using OpenGL compute shaders.

## Overview

The CPU versions (v5 and v6) rebuild the tree in host memory every frame; they are described at the end. The GPU version parallelizes every phase: bounding box computation, tree construction, mass propagation, pruning, and force evaluation. The tree layout uses a flat node array with `firstChild` and `next` indices. The node struct has the same memory layout in C++ and GLSL (see `Node.h`).

## Phase 1 — Bounding box

A parallel reduction over all particle positions computes the axis-aligned bounding box that becomes the root node's spatial extent. Each work group reduces 1024 particles to one min/max pair in shared memory, halving the number of candidates at every step. A second shader repeats this on the resulting pairs until only one is left.

## Phase 2 — Morton sort

Each particle's position is quantized to a 1024³ grid and its coordinates are interleaved into a 30-bit Morton code. A bitonic sort orders the codes, and the positions, velocities and masses are rearranged to match. Particles that are close in space end up close in memory, so the threads of a work group follow similar paths through the tree in Phase 8.

## Phase 3 — Tree expansion

Rather than inserting particles one by one from the root (which would require locks), the GPU first builds the upper levels of the tree without looking at any particle. Starting from the root, every node of a level is split into 8 children in parallel. This "father tree" is deepened until there are fewer than 2 particles per leaf on average, up to 7 levels. Each of its leaves becomes an independent task.

## Phase 4 — Particle assignment

Each particle is mapped to the task whose cell contains it, in three parallel passes:

1. **Count** — an atomic counter per task gives the number of particles, and each particle its position within the task.
2. **Prefix sum** — scanning the counts gives the offset of each task's list.
3. **Scatter** — each particle index is written to its task's slice of a shared array.

The result is a compact array: all particles of task 0 first, then task 1, and so on.

## Phase 5 — Parallel insertion

One thread per task builds the subtree below its leaf. Every task owns a slice of the node array with 20 nodes per particle, so the threads never touch the same nodes and need no synchronization. Within a task, particles are inserted one by one, splitting a leaf when it already holds another particle.

Two particles are merged into a single body when they are closer than 10⁻³, when 16 splits were not enough to separate them, or when the slice has no nodes left. The last rule makes it impossible for a task to write into its neighbour's nodes, at the cost of a small loss of accuracy in extreme clusters.

## Phase 6 — Mass propagation

Each task computes the masses and centers of mass of its own subtree right after building it, from the bottom up. The father tree is then processed one level per dispatch, from the deepest level to the root.

## Phase 7 — Pruning

Empty nodes are unlinked: every parent points at its first occupied child, and occupied siblings are chained through `next`. This is done top-down, one level per dispatch, because the last child inherits the already corrected `next` of its parent. The subtrees are pruned last, in parallel. After this the force walk never visits an empty node.

## Phase 8 — Force evaluation

One thread per particle walks the tree from the root, applying the Barnes-Hut opening criterion at each node:

```
s² < θ² · d²        (θ = 0.5)
```

where `s` is the longest side of the node's bounding box and `d` is the distance to its center of mass. If it holds, or the node is a leaf, the node acts as a single body and the thread jumps to `next`, skipping the whole subtree. Otherwise it descends to `firstChild`. No stack or recursion is needed.

The top four levels (585 nodes, visited by every thread) are copied to shared memory once per work group, so those reads never reach global memory. They take 28 KB, which fits the 32 KB that every OpenGL 4.3 driver guarantees.

## The CPU versions

v5 and v6 share one octree (`Octree.h`), which works differently from the one above. It sorts the particles by a 63-bit Morton code first. After that, the particles of any octree cell are contiguous, so a node is just a range of the array, and splitting it means finding where the next three bits of the code change. Nothing is inserted, so no locks, atomic counters or spare nodes are needed, and particles at the same position simply stay in one leaf.

The forces are computed for groups of up to 128 neighbouring particles. The tree is walked once per group, collecting the nodes and particles that act on it, and the lists are then evaluated with SIMD instructions. Distant nodes contribute their quadrupole moment as well as their mass.

v6 runs the sort, the tree build and the groups on all cores; v5 is the same code on one thread.

## The WebGPU version

The version in `web/` replaces the octree with a binary tree that needs far less memory. [docs/WRITEUP.md](docs/WRITEUP.md) explains it.
