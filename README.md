# Gravitas

A 3D N-body gravitational simulation built to explore CPU and GPU parallel programming. Particles attract each other through Newtonian gravity, computed by seven interchangeable solvers that range from brute-force O(n²) to Barnes-Hut O(n log n). An OpenGL renderer draws them in real time with a bloom effect.

![A disk of 20,000 particles collapsing into filaments and clusters](docs/galaxy.png)

*20,000 particles after 120 steps with the parallel Barnes-Hut solver. Color shows speed: blue is slow, orange is faster, yellow is fastest.*

## Quick start

On macOS, first run `brew install cmake libomp`. See [Requirements](#requirements) for other systems.

```bash
cmake -S . -B build
cmake --build build --parallel
./build/N-body -v 6 -n 20000 -t 0.004 -seed 1
```

**Press Space to start**: the simulation opens paused. This command runs the simulation shown in these images.

![The same disk at steps 0, 50, 120 and 200](docs/evolution.png)

## Each CPU version is faster than the last

![Speedup of each CPU solver over v1 with 100,000 particles](docs/speedup.png)

With 100,000 particles, one simulation step went from **13.2 seconds to 0.14 seconds** on the same laptop:

| Step | What changed | Time per step | Over the previous one | Over v1 |
|------|--------------|---------------|-----------------------|---------|
| v1 | Brute force on one thread | 13,244 ms | | 1× |
| v2 | Same algorithm on all cores | 3,421 ms | 3.9× | 3.9× |
| v5 | Better algorithm on one thread | 1,064 ms | 3.2× | 12× |
| v6 | Better algorithm on all cores | 139 ms | 7.7× | **95×** |

A better algorithm on a single thread (v5) beats brute force on every core (v2), and combining both ideas (v6) multiplies the gains. The advantage of Barnes-Hut grows with the number of particles; below roughly 15,000, v2 is still faster than v5.

v3, v4 and v7 move the same algorithms to the GPU. They are not timed here because macOS cannot run them. To measure them on a computer with OpenGL 4.3, build with `-DGRAVITAS_BUILD_TOOLS=ON` and run `./build/figures benchmark 7 100000`, which prints the milliseconds per step.

## Solvers

| `-v` | Algorithm | Runs on | Complexity | macOS |
|------|-----------|---------|------------|-------|
| 1 | Brute force | CPU, one thread | O(n²) | yes |
| 2 | Brute force | CPU, all cores (OpenMP) | O(n²) | yes |
| 3 | Brute force | GPU | O(n²) | no |
| 4 | Brute force, tiled | GPU, shared memory | O(n²) | no |
| 5 | Barnes-Hut | CPU, one thread | O(n log n) | yes |
| 6 | Barnes-Hut | CPU, all cores (OpenMP) | O(n log n) | yes |
| 7 | Barnes-Hut | GPU | O(n log n) | no |

The GPU solvers use compute shaders, which need OpenGL 4.3. macOS stops at OpenGL 4.1, so only the CPU solvers run there.

**Brute force** adds up the pull of every other particle. v4 follows [GPU Gems 3, chapter 31](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda): each work group loads tiles of 320 particles into shared memory, so global memory is read once per group instead of once per thread.

**Barnes-Hut** rebuilds an octree every step and treats distant groups of particles as a single body. A node of size `s` at distance `d` is approximated when `s/d < θ`, with θ = 0.5. The tree walk is stackless: each node stores the index of the `next` node to visit.

**Integration** is leapfrog in all seven solvers: velocities are kept half a step ahead of positions, which keeps orbits stable over long runs. Plummer softening (`-s`) avoids infinite forces when particles get very close.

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

[BarnesHutExplained.md](BarnesHutExplained.md) covers each phase in detail.

## Performance

![Time per step against the number of particles, for the four CPU solvers](docs/performance.png)

| Particles | v1 | v2 | v5 | v6 | v6 speedup over v1 |
|---|---|---|---|---|---|
| 1,000 | 1.3 ms | 0.4 ms | 1.6 ms | 0.6 ms | **2.0×** |
| 10,000 | 129 ms | 33.2 ms | 40.8 ms | 8.1 ms | **16×** |
| 20,000 | 521 ms | 130 ms | 98.9 ms | 18.2 ms | **29×** |
| 100,000 | 13,244 ms | 3,421 ms | 1,064 ms | 139 ms | **95×** |

Measured on an Apple M1 (8 cores) with a solid ball of particles (`-i 5`), without rendering.

## Accuracy

The test suite compares every solver with an exact sum over all pairs, for all the initial shapes plus dense clusters and coincident particles:

| Solvers | Mean force error | Worst single particle |
|---------|------------------|-----------------------|
| Brute force (v1–v4) | < 0.001% | < 0.1% |
| Barnes-Hut (v5–v7), θ = 0.5 | up to 3.2%, depending on the shape | 7.5% |

A two-body circular orbit keeps its separation and energy within 0.1% after 5,000 steps (about 11 revolutions) in every solver.

Run the tests with:

```bash
ctest --test-dir build --output-on-failure
```

The `gpu` test is skipped on computers without OpenGL 4.3. The GPU solvers have been verified on Mesa's software renderer (OpenGL 4.5), not on a physical GPU.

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
| `-v` | Solver, 1–7 | 1 |
| `-n` | Number of particles | 100 |
| `-i` | Initial shape, 1–6 | 2 |
| `-t` | Time step | 0.001 |
| `-s` | Squared Plummer softening | 0.0935 |
| `-seed` | Random seed, to repeat a run | random |
| `-f` | Load the particles from a file | |
| `-h` | Show the help | |

| `-i` | Shape |
|------|-------|
| 1 | Cube |
| 2 | Galaxy disk. The seed picks a wide disk or a compact one with a random structure |
| 3 | Three bodies orbiting on an equilateral triangle (ignores `-n`) |
| 4 | Sphere surface. The seed decides whether it expands, collapses or spins |
| 5 | Solid ball, which collapses |
| 6 | Cube surface |

![Four of the initial shapes](docs/shapes.png)

## Controls

| Input | Action |
|-------|--------|
| Space | Start / pause |
| Click and drag | Rotate the camera |
| Scroll | Zoom |
| B | Toggle bloom |
| I / D | Increase / decrease bloom intensity |
| Q | Toggle drawing closer particles larger (1,000 particles or more) |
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
    Solver -->|v5| Octree
    Solver -->|v6| OctreeCPU[ParallelOctreeCPU]
    Solver -->|v7| OctreeGPU[ParallelOctreeGPU]
```

CPU solvers work on arrays in host memory, which are uploaded for drawing after each step. GPU solvers update the same OpenGL buffers the renderer reads.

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
