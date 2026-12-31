# How Gravitas simulates a million particles on a laptop

Every particle in a galaxy pulls on every other one. For 100,000 particles that is 10 billion pairs per step. This is the story of getting that down from seconds to milliseconds, without giving up on the physics being right.

All timings are from an Apple M1 laptop in Low Power Mode.

## Start with an honest baseline

It is easy to report a large speedup over slow code. The first brute-force loop skipped the particle itself with an `if`, which kept the compiler from using SIMD instructions. With softened gravity, the pull of a particle on itself is exactly zero, so the check isn't needed. Removing it and storing each coordinate in its own array made the baseline about 4× faster.

Every speedup here is measured against that version. It takes 3,570 ms per step with 100,000 particles.

## Let the sort build the tree

Barnes-Hut puts the particles in a tree and treats distant branches as single bodies, which turns O(n²) into O(n log n). The first version inserted particles one at a time. Doing that in parallel needs either locks or a careful split of the work, and it leaves the tree scattered across memory.

The current version sorts first. A Morton code interleaves the bits of a particle's x, y and z coordinates, so sorting by it follows a Z-shaped curve through space. Afterwards, the particles of any octree cell are next to each other in memory. A node is just a range of the array, and splitting it is a binary search.

That order helps again when computing the forces. Groups of up to 128 neighbouring particles see almost the same tree, so it is walked once per group. The walk produces a list of bodies, and SIMD instructions run through it for each particle.

With 100,000 particles this takes 179 ms on one thread and 49 ms on all cores: **72× faster than the baseline**.

## Accuracy is part of performance

Any tree code can be made faster by approximating more, so speed means little without the error next to it.

![Force error against time, and change of energy over time](accuracy.png)

Replacing a branch by its total mass ignores its shape. Quadrupole moments add the next term: how the mass is spread around its center. At θ = 0.5 this reduces the mean error on a galaxy from 0.1% to 0.017%. Each step costs more, but a larger θ then reaches the same error in less time.

Energy is an independent check, because nothing in the code forces it to stay constant. Over 3,000 steps of a stable galaxy, the total energy changes by at most 0.005% with θ = 0.5 and 0.02% with θ = 1. With exact forces the change is 0.0004%, which is what the integrator itself contributes.

## Galaxies that don't fall apart

The first galaxies were disks with made-up velocities, and they simply collapsed. A real disk galaxy survives because its motion balances its gravity, and because it sits in a halo of dark matter that holds most of the mass.

The current model follows Hernquist (1993):

- **Halo and bulge** are spheres. The Jeans equation gives the random speeds that support them against the gravity of the whole galaxy.
- **The disk** rotates at the speed its gravity requires, with enough random motion to keep it from breaking into clumps (Toomre's criterion).

The test is the virial ratio 2K/|W|, which is 1 in equilibrium. It falls between 0.98 and 1.02 for all eight seeds tested, and the disk keeps its size for 1,500 steps.

With stable galaxies, a collision means something. Two of them on a parabolic orbit pull bridges and tails out of each other, as in photographs of real interacting galaxies.

## Moving it all to the GPU

The OpenGL solver (v7) builds an octree with compute shaders. It has two problems: macOS doesn't support the OpenGL version it needs, and it reserves 20 nodes per particle, close to 1 GB for a million particles. WebGPU solves the first one and makes the second one worse, because its default limit is 128 MB per buffer.

So the WebGPU solver uses a different tree, the linear bounding volume hierarchy of Karras (2012). It is a binary tree over the sorted particles with exactly n − 1 internal nodes, and each node can work out its own range and children independently. The whole tree appears in a single dispatch. Its largest buffer takes 32 bytes per particle, or 32 MB for a million.

Each step runs these phases on the GPU:

1. Bounding box and Morton codes
2. Radix sort, in 8 passes of 4 bits
3. Tree construction
4. Masses and boxes, from the bottom up
5. Forces, with a walk that needs no stack
6. Integration

**The subtle part is phase 4.** The usual approach lets two threads race to each parent: the first one stops and the second one continues, reading what the first one wrote. That relies on writes becoming visible in order, which WebGPU does not promise, so it could work on one GPU and fail silently on another. Here, a node that becomes ready goes on a list, and the *next* dispatch processes that list. WebGPU does guarantee that a dispatch sees the writes of the ones before it. The number of passes is bounded by the height of the tree, and the unused ones are empty.

**The surprise was where the time went.** Sorting and building the tree took under 5 ms for 100,000 particles; the walk took about 70. Summing nodes of up to 8 particles directly shortened it. Sharing one walk between neighbours, which helps so much on the CPU, only won when the error had to be very small. For an interactive simulation, individual walks at θ = 0.8 were clearly faster, with a mean error of about 0.6%.

The result is 17 ms per step for 100,000 particles and **177 ms for a million**.

## What I would do next

- Run the OpenGL solvers on a physical GPU. So far they have only been verified on a software renderer.
- Add quadrupole moments to the WebGPU solver.
- Give particles individual time steps. The dense centers need short ones, and everything else is held back by them.

## References

- J. Barnes and P. Hut, "A hierarchical O(N log N) force-calculation algorithm", *Nature*, 1986
- L. Hernquist, "N-body realizations of compound galaxies", *Astrophysical Journal Supplement*, 1993
- T. Karras, "Maximizing parallelism in the construction of BVHs, octrees, and k-d trees", *High Performance Graphics*, 2012
- A. Prokopenko and D. Lebrun-Grandié, "Revising Apetrei's bounding volume hierarchy construction algorithm to allow stackless traversal", 2024
