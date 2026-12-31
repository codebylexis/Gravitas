# How Gravitas simulates a million particles on a laptop

Every particle in a galaxy pulls on every other one. For 100,000 particles that is 10 billion pairs per step. This is the story of getting that down from seconds to milliseconds, without giving up on the physics being right.

All timings are from an Apple M1 laptop.

## Start with an honest baseline

It is easy to report a large speedup over slow code. The first brute-force loop skipped the particle itself with an `if`, which kept the compiler from using SIMD instructions. With softened gravity, the pull of a particle on itself is exactly zero, so the check isn't needed. Removing it and storing each coordinate in its own array made the baseline about 4× faster.

Every speedup here is measured against that version. It takes 3,383 ms per step with 100,000 particles.

## Let the sort build the tree

Barnes-Hut puts the particles in a tree and treats distant branches as single bodies, which turns O(n²) into O(n log n). The first version inserted particles one at a time. Doing that in parallel needs either locks or a careful split of the work, and it leaves the tree scattered across memory.

The current version sorts first. A Morton code interleaves the bits of a particle's x, y and z coordinates, so sorting by it follows a Z-shaped curve through space. Afterwards, the particles of any octree cell are next to each other in memory. A node is just a range of the array, and splitting it is a binary search.

That order helps again when computing the forces. Groups of up to 128 neighbouring particles see almost the same tree, so it is walked once per group. The walk produces a list of bodies, and SIMD instructions run through it for each particle.

With 100,000 particles this takes 173 ms on one thread and 46 ms on all cores: **73× faster than the baseline**.

## Accuracy is part of performance

Any tree code can be made faster by approximating more, so speed means little without the error next to it.

![Force error against time, and change of energy over time](accuracy.png)

Replacing a branch by its total mass ignores its shape. Quadrupole moments add the next term: how the mass is spread around its center. At θ = 0.5 this reduces the mean error on a galaxy from 0.1% to 0.017%. Each step costs more, but a larger θ then reaches the same error in less time.

Energy is an independent check, because nothing in the code forces it to stay constant. Over 3,000 steps of a stable galaxy, the total energy changes by at most 0.005% with θ = 0.5 and 0.02% with θ = 1. With exact forces the change is 0.0004%, which is what the integrator itself contributes.

## Let cells act on cells

Barnes-Hut groups the sources, but every group of targets still walks the tree on its own. Two neighbours in the outskirts of a galaxy feel almost the same pull from its center, and that pull is computed again and again. The fast multipole method (v8) computes it once for a whole cell. This solver works, but I am still tuning it.

The potential of a unit mass is g(r) = 1/√(r² + ε²). Take a target x in a cell with center a, and a source y in a cell with center b. Write R = a − b for the large distance between the centers, and d = x − a and s = y − b for the small offsets inside the cells. Then x − y = R + d − s, and the Taylor series around R is

> g(R + d − s) = Σₙ Σₘ (dⁿ / n!) · ((−s)ᵐ / m!) · Dⁿ⁺ᵐ g(R)

where n and m run over triples of exponents. The point is that **d and s ended up in separate factors**. The sum over the sources doesn't depend on the target, so it is done once. That gives three stages:

1. **Up the tree.** Each cell gets its moments, Mₘ = Σ mass · sᵐ / m!. Parents combine the moments of their children.
2. **Across.** For each pair of distant cells, moments times derivatives of g give the coefficients of a series in d, which is added to the target cell.
3. **Down the tree.** Each cell passes its series on to its children, and each leaf evaluates it at its particles. Cells that are too close are summed directly.

Each cell interacts with a roughly constant number of others, however large the system is, so the total is O(n). The series is cut off at degree 5, which leaves 56 terms.

![Time per particle against the number of particles, and force error against time](multipole.png)

With a million particles in a galaxy, v8 takes 493 ms per step and v6 takes 1,021 ms, and the mean error is three times smaller. With 10,000, v6 is faster: there are too few particles to share each series.

**Newton's third law comes for free.** Swapping the two cells flips the sign of R, and with it every term of the force between them. Both sides make the same error, so it cancels in the total momentum. During 1,000 steps of a collision, momentum changes by 1 part in 100 million. With Barnes-Hut it is 1 part in 70,000.

**The average hid a problem.** The mean error looked excellent from the start, but a few particles were off by several percent. They were stragglers far outside the galaxy, sharing huge cells in which a single series can't be accurate. Two changes fixed it:

- Unusually large cells are split until each particle is alone.
- Heavy cells have to be farther away than light ones before they are approximated, as Dehnen (2002) proposes. A straggler gets most of its pull from one heavy cell, so that is the interaction that has to be right.

I first tuned this on one random galaxy, and it passed. The same test built with another compiler drew a different galaxy, and failed. Over 40 galaxies of 3,000 particles, the final settings keep the worst particle below 2.1%.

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

The result is 18 ms per step for 100,000 particles and **180 ms for a million**.

## What I would do next

- Run the OpenGL solvers on a physical GPU. So far they have only been verified on a software renderer.
- Add quadrupole moments to the WebGPU solver.
- Make the fast multipole method faster than Barnes-Hut on small systems too.
- Bring it to the GPU, where cells acting on cells are as independent as particles are.
- Give particles individual time steps. The dense centers need short ones, and everything else is held back by them.

## References

- J. Barnes and P. Hut, "A hierarchical O(N log N) force-calculation algorithm", *Nature*, 1986
- W. Dehnen, "[A hierarchical O(N) force calculation algorithm](https://arxiv.org/abs/astro-ph/0202512)", *Journal of Computational Physics*, 2002
- L. Hernquist, "N-body realizations of compound galaxies", *Astrophysical Journal Supplement*, 1993
- T. Karras, "Maximizing parallelism in the construction of BVHs, octrees, and k-d trees", *High Performance Graphics*, 2012
- A. Prokopenko and D. Lebrun-Grandié, "Revising Apetrei's bounding volume hierarchy construction algorithm to allow stackless traversal", 2024
