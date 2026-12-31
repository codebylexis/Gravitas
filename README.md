# Gravitas

[![Tests](https://github.com/codebylexis/Gravitas/actions/workflows/tests.yml/badge.svg)](https://github.com/codebylexis/Gravitas/actions/workflows/tests.yml)

A 3D gravity simulation of galaxies, built to explore CPU and GPU parallel programming. Nine solvers compute the same physics, from a brute-force loop to a fast multipole method and a tree built entirely on the GPU, and each one is tested against the exact answer.

![Two galaxies of stars and dark matter pass through each other and throw out tidal tails](docs/collision.gif)

*Two disk galaxies collide: 100,000 particles, half of them invisible dark matter. The bridges and tails are not scripted; they come out of the gravity. [Full quality video](docs/collision.mp4)*

**[Try it in your browser](https://codebylexis.github.io/Gravitas/)** (needs WebGPU: a current Chrome, Edge or Safari) · **[How it works](docs/WRITEUP.md)**

## Highlights

- **1,000,000 particles on a laptop GPU** in 180 ms per step, and 100,000 in 18 ms, with a WebGPU solver that sorts the particles and rebuilds its tree every step.
- **73× faster than brute force** on the CPU with 100,000 particles, measured against a baseline that already uses SIMD.
- **In progress: a fast multipole method** (v8), already 2.1× faster than v6 on a galaxy of a million particles, with a third of the error.
- **0.02% mean force error** at the default settings on a galaxy, thanks to quadrupole moments.
- **Galaxies in equilibrium**: a rotating disk and a bulge in a dark matter halo, which stay stable until something hits them.

## Quick start

On macOS, first run `brew install cmake libomp`. See [Requirements](#requirements) for other systems.

```bash
cmake -S . -B build
cmake --build build --parallel
./build/N-body -i 7 -n 50000 -t 0.0035 -seed 1
```

**Press Space to start**: the simulation opens paused. Scroll out to see both galaxies.

To run the browser version locally: `python3 -m http.server -d web`, then open http://localhost:8000.

![The collision at steps 0, 330, 600 and 1000](docs/evolution.png)

## Each CPU version is faster than the last

![Speedup of each CPU solver over v1 with 100,000 particles](docs/speedup.png)

With 100,000 particles, one simulation step went from **3.4 seconds to 0.05 seconds** on the same laptop:

| Step | What changed | Time per step | Over the previous one | Over v1 |
|------|--------------|---------------|-----------------------|---------|
| v1 | Brute force on one thread, with SIMD | 3,383 ms | | 1× |
| v2 | Same algorithm on all cores | 998 ms | 3.4× | 3.4× |
| v5 | Better algorithm on one thread | 173 ms | 5.8× | 20× |
| v6 | Better algorithm on all cores | 46 ms | 3.7× | **73×** |

A better algorithm on a single thread (v5) beats brute force on every core (v2), and combining both ideas (v6) multiplies the gains. The advantage of Barnes-Hut grows with the number of particles; below roughly 12,000, v2 is still faster than v5.

### In progress: v8, for even larger systems

Barnes-Hut still does more work per particle as the system grows. The fast multipole method (v8) doesn't. It works and passes the same tests as the other solvers, but it is still being tuned: the goal is to make it faster than v6 on small systems too.

![Left: time per particle against the number of particles; v6 rises and v8 falls. Right: force error against time; v8 is faster at every error](docs/multipole.png)

| Particles in a galaxy | v6 | v8 | Speedup | Mean error, v6 → v8 |
|---|---|---|---|---|
| 10,000 | 5.4 ms | 7.5 ms | 0.7× | 0.016% → 0.027% |
| 100,000 | 78 ms | 59 ms | 1.3× | 0.019% → 0.009% |
| 1,000,000 | 1,021 ms | 493 ms | **2.1×** | 0.022% → 0.007% |
| 2,000,000 | 2,213 ms | 918 ms | **2.4×** | 0.024% → 0.006% |

At the same error of 0.02%, v8 is 2.8× faster with 200,000 particles. The labels in the right chart are values of θ. Below about 40,000 particles v6 is still faster, so it remains the default.

## Solvers

| `-v` | Algorithm | Runs on | Complexity | macOS |
|------|-----------|---------|------------|-------|
| 1 | Brute force | CPU, one thread | O(n²) | yes |
| 2 | Brute force | CPU, all cores (OpenMP) | O(n²) | yes |
| 3 | Brute force | GPU | O(n²) | no |
| 4 | Brute force, tiled | GPU, shared memory | O(n²) | no |
| 5 | Barnes-Hut | CPU, one thread | O(n log n) | yes |
| 6 | Barnes-Hut | CPU, all cores (OpenMP) | O(n log n) | yes |
| 7 | Barnes-Hut, octree | GPU | O(n log n) | no |
| 8 | Fast multipole method (in progress) | CPU, all cores (OpenMP) | O(n) | yes |
| [web](web/) | Barnes-Hut, linear BVH | GPU, WebGPU | O(n log n) | yes |

v3, v4 and v7 use OpenGL compute shaders, which need OpenGL 4.3. macOS stops at OpenGL 4.1, so they don't run there. The WebGPU solver runs in a browser on every system, including macOS.

**Brute force** adds up the pull of every other particle. v4 follows [GPU Gems 3, chapter 31](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda): each work group loads tiles of 320 particles into shared memory, so global memory is read once per group instead of once per thread.

**Barnes-Hut** rebuilds a tree every step and treats distant groups of particles as a single body. A node of size `s` at distance `d` is approximated when `s/d < θ`, with θ = 0.5 by default.

- **v5 and v6** sort the particles in Morton order, so that every tree node is a contiguous range of memory. Groups of up to 128 neighbouring particles share one walk of the tree, and SIMD instructions evaluate the result. Distant nodes use their quadrupole moment, not just their mass.
- **v7** builds an octree with compute shaders, in the eight phases below.
- **WebGPU** sorts with a GPU radix sort and builds a linear bounding volume hierarchy ([Karras, 2012](https://research.nvidia.com/publication/2012-06_maximizing-parallelism-construction-bvhs-octrees-and-k-d-trees)). It uses about 2 nodes per particle, where v7 reserves 20.

**Fast multipole (v8, in progress)** also treats the *targets* as groups. The pull of one distant cell on another is computed once, as a Taylor series with 56 terms that every particle in the cell shares. It follows [Dehnen (2002)](https://arxiv.org/abs/astro-ph/0202512). Because both cells of a pair use the same approximation, action equals reaction and momentum is conserved. The [write-up](docs/WRITEUP.md#let-cells-act-on-cells) derives it.

**Integration** is leapfrog in every solver: velocities are kept half a step ahead of positions, which keeps orbits stable over long runs. Plummer softening (`-s`) avoids infinite forces when particles get very close.

### GPU Barnes-Hut pipeline (v7)

Every phase is a compute shader; particle data never returns to the CPU.

1. **Bounding box** — parallel reduction over all positions
2. **Morton sort** — bitonic sort along a Z-order curve, so nearby particles are close in memory
3. **Expansion** — the upper tree levels are created one level at a time
4. **Assignment** — count, prefix sum and scatter group the particles by subtree
5. **Insertion** — one thread builds each subtree, without locks
6. **Propagation** — masses and centers of mass flow up to the root
7. **Pruning** — empty nodes are unlinked from the traversal
8. **Forces and integration** — one thread per particle walks the tree, then moves the particle

[BarnesHutExplained.md](BarnesHutExplained.md) covers each phase in detail. The [write-up](docs/WRITEUP.md) explains the CPU and WebGPU versions.

## Performance

![Time per step against the number of particles, for the five CPU solvers](docs/performance.png)

| Particles | v1 | v2 | v5 | v6 | v8 | v6 speedup over v1 |
|---|---|---|---|---|---|---|
| 1,000 | 0.32 ms | 0.15 ms | 0.51 ms | 0.42 ms | 0.50 ms | 0.8× |
| 10,000 | 36.0 ms | 9.9 ms | 11.7 ms | 3.8 ms | 5.0 ms | **9.5×** |
| 20,000 | 140 ms | 40.8 ms | 23.6 ms | 7.3 ms | 13.6 ms | **19×** |
| 100,000 | 3,383 ms | 998 ms | 173 ms | 46.4 ms | 53.6 ms | **73×** |
| 1,000,000 | | | 2,145 ms | 584 ms | 520 ms | |

Fastest of three rounds on an Apple M1 (8 cores), with a solid ball of particles (`-i 5`), the default θ and no rendering. On this even shape v8 needs more particles to overtake v6 than on a galaxy, about 200,000, but its mean error is also about three times smaller.

The WebGPU solver, on the GPU of the same laptop:

| Particles | Time per step |
|---|---|
| 10,000 | 3.9 ms |
| 100,000 | 17.6 ms |
| 1,000,000 | 180 ms |

These two tables can't be compared directly: the WebGPU solver was timed on a galaxy with θ = 0.8, where its mean force error is about 0.6%. v3, v4 and v7 have no timings because macOS can't run them. On a computer with OpenGL 4.3, build with `-DGRAVITAS_BUILD_TOOLS=ON` and run `./build/figures benchmark 7 100000`.

## Accuracy

![Left: force error against time for several values of theta, with and without quadrupoles. Right: change of the total energy over 3,000 steps](docs/accuracy.png)

**Quadrupole moments pay off.** They make a step slower at the same θ, but allow a larger θ for the same error: 0.1% takes about 10 ms with masses only and about 6 ms with quadrupoles (20,000 particles).

The test suite compares every solver with an exact sum over all pairs, for all the initial shapes plus dense clusters and coincident particles:

| Solvers | Mean force error | Worst single particle |
|---------|------------------|-----------------------|
| Brute force (v1–v4) | < 0.001% | < 0.1% |
| Barnes-Hut, CPU (v5, v6), θ = 0.5 | up to 0.08%, depending on the shape | 0.7% |
| Fast multipole (v8), θ = 0.4 | up to 0.03% | 1.1% |
| Barnes-Hut, OpenGL (v7), θ = 0.5 | up to 3.2% | 7.5% |
| Barnes-Hut, WebGPU, θ = 0.8 | up to 1.0% on galaxies | 4.2% |

It also checks that orbits stay closed, that a collapsing sphere keeps its energy (in 1,000 steps, v6 drifts by 0.03% and v8 by 0.002%), and that galaxies start in equilibrium (2K/|W| between 0.98 and 1.02 for eight seeds, where 1 is perfect) and keep their size.

For v8 it also checks that the error falls with distance as fast as the theory predicts, and that all the forces add up to zero. During 1,000 steps of a galaxy collision, the total momentum changes by 1 part in 100 million with v8 and by 1 part in 70,000 with v6.

```bash
ctest --test-dir build --output-on-failure   # native solvers
node web/test/run.mjs                        # WebGPU solver, in headless Chrome
```

The `gpu` test is skipped on computers without OpenGL 4.3. The WebGPU solver has been tested on an Apple M1 GPU. The OpenGL solvers (v3, v4 and v7) have been verified on Mesa's software renderer, not on a physical GPU.

## Requirements

- CMake 3.16 or newer, and a C++17 compiler
- OpenMP — on macOS: `brew install libomp`
- Python 3, used by glad to generate the OpenGL loader
- OpenGL 4.1, or 4.3 for the GPU solvers
- On Linux, the window system headers. On Debian and Ubuntu: `sudo apt install xorg-dev libwayland-dev libxkbcommon-dev`

CMake downloads GLFW, glad and GLM on the first build. With Visual Studio, build with `cmake --build build --config Release` and run `build\Release\N-body.exe`.

## Options

| Option | Description | Default |
|--------|-------------|---------|
| `-v` | Solver, 1–8 | 6 |
| `-n` | Number of particles | 20000 |
| `-i` | Initial shape, 1–7 | 2 |
| `-t` | Time step | 0.001 |
| `-s` | Squared Plummer softening | 0.0025 for galaxies, 0.0935 for the rest |
| `-theta` | Opening angle of the tree solvers. Smaller is more accurate and slower | 0.5, or 0.4 for v8 |
| `-seed` | Random seed, to repeat a run | random |
| `-f` | Load the particles from a file | |
| `-h` | Show the help | |

| `-i` | Shape |
|------|-------|
| 1 | Cube |
| 2 | Disk galaxy in equilibrium, with a bulge and a dark matter halo |
| 3 | Three bodies orbiting on an equilateral triangle (ignores `-n`) |
| 4 | Sphere surface. The seed decides whether it expands, collapses or spins |
| 5 | Solid ball, which collapses |
| 6 | Cube surface |
| 7 | Two of those galaxies on a collision course. The seed sets their tilt |

![A single galaxy after 300 steps, -i 2](docs/galaxy.png)

![Four of the other shapes](docs/shapes.png)

## Controls

| Input | Action |
|-------|--------|
| Space | Start / pause |
| Click and drag | Rotate the camera |
| Scroll | Zoom |
| B | Toggle bloom |
| I / D | Increase / decrease bloom intensity |
| Q | Toggle drawing closer particles larger |
| Esc | Quit |

## Program structure

```mermaid
flowchart TD
    main[main.cpp] --> Factory
    main --> RenderLoop
    main --> Input[WindowInputManager]
    Factory -->|creates| Init[ParticleSystemInitializer<br/>one per shape]
    Factory -->|creates| Solver[ParticleSolver<br/>one per version]
    RenderLoop -->|update and draw| Sim[ParticleSimulation]
    Input -->|camera, bloom, pause| Sim
    Sim --> Solver
    Sim --> System[ParticleSystem<br/>positions, velocities, masses]
    Sim --> Drawer[ParticleDrawer<br/>Camera and Bloom]
    Init -->|generates| System
    Init -->|galaxies| Galaxy[Galaxy<br/>equilibrium model]
    Solver -->|v5, v6| Octree
    Solver -->|v8| FastMultipole
    FastMultipole --> Octree
    Solver -->|v7| OctreeGPU[ParallelOctreeGPU]
```

CPU solvers work on arrays in host memory, which are uploaded for drawing after each step. GPU solvers update the same OpenGL buffers the renderer reads.

The browser version in `web/` is separate and has no dependencies or build step: `simulation.js` runs the solver, `renderer.js` draws, and `galaxy.js` creates the galaxies.

To add a solver or a shape, implement `ParticleSolver` or `ParticleSystemInitializer` and register it in `enums.h` and `Factory.cpp`.

To regenerate the images in this file, see [tools/make_figures.py](tools/make_figures.py).

## Particle file format

```
Particle System with 3 particles:
Particle ID: 0
Position: (5.8337, 4.6008, 3.35599)
Velocity: (-1.15428, 1.8317, 0)
Acceleration: (0, 0, 0)
Mass: 0.625
...
```

`Mass` must be the last field of each particle. The ID and acceleration are optional and ignored. The camera looks at (2.5, 2.5, 2.5), the center of the 5×5×5 region where the built-in shapes start.

## License

[MIT](LICENSE)
