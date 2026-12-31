// Checks the GPU simulation against exact sums computed on the CPU. Runs in a browser; see run.mjs.

import { Simulation } from "../simulation.js";
import { singleGalaxy, collidingGalaxies, SQUARED_SOFTENING } from "../galaxy.js";

async function getDevice() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) return null;
  const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize, maxBufferSize } });
  return { device, name: `${adapter.info.vendor} ${adapter.info.architecture}`.trim(), fallback: Boolean(adapter.info.isFallbackAdapter) };
}

// Exact acceleration and potential of particle i
function exact(bodies, i) {
  let ax = 0, ay = 0, az = 0, potential = 0;
  for (let j = 0; j < bodies.length; j += 4) {
    const dx = bodies[j] - bodies[4 * i], dy = bodies[j + 1] - bodies[4 * i + 1], dz = bodies[j + 2] - bodies[4 * i + 2];
    const inverse = 1 / Math.sqrt(dx * dx + dy * dy + dz * dz + SQUARED_SOFTENING);
    const scale = bodies[j + 3] * inverse ** 3;
    ax += dx * scale;
    ay += dy * scale;
    az += dz * scale;
    if (j !== 4 * i) potential -= bodies[j + 3] * inverse;
  }
  return { force: [ax, ay, az], potential };
}

function energy(bodies, velocities, kick) {
  let kinetic = 0, potential = 0, virial = 0;
  for (let i = 0; i < bodies.length / 4; i++) {
    const at = exact(bodies, i), mass = bodies[4 * i + 3];
    for (let axis = 0; axis < 3; axis++) {
      kinetic += 0.5 * mass * (velocities[4 * i + axis] + at.force[axis] * kick) ** 2;
      virial += mass * bodies[4 * i + axis] * at.force[axis];
    }
    potential += 0.5 * mass * at.potential;
  }
  return { total: kinetic + potential, virialRatio: (-2 * kinetic) / virial };
}

const weightedMass = (bodies) => {
  let sum = 0;
  for (let i = 0; i < bodies.length; i += 4) sum += bodies[i + 3] * Math.hypot(bodies[i], bodies[i + 1], bodies[i + 2]);
  return sum;
};

export async function runTests() {
  const gpu = await getDevice();
  if (!gpu) return { skipped: "WebGPU is not available" };
  const { device } = gpu, results = [];
  const check = (ok, text) => results.push({ ok, text });
  device.addEventListener("uncapturederror", (event) => check(false, `WebGPU error: ${event.error.message}`));
  const create = (state, options) => Simulation.create(device, {
    ...state, theta: 0.8, squaredSoftening: SQUARED_SOFTENING, timeStep: 0, ...options,
  });

  // With an opening angle close to zero, every node is opened and the result must be the exact
  // sum. That tests the tree and the walk separately from the quality of the approximation.
  const checkForces = async (name, state, theta, maxMean, maxWorst) => {
    const n = state.bodies.length / 4, simulation = await create(state, { theta });
    simulation.step();
    const [bodies, forces, keys, nodes] = await Promise.all([
      simulation.read(simulation.sortedBodies), simulation.read(simulation.forces),
      simulation.read(simulation.keys[0], Uint32Array), simulation.read(simulation.nodes),
    ]);
    simulation.destroy();

    let mean = 0, worst = 0;
    const samples = Math.min(n, 1000);
    for (let s = 0; s < samples; s++) {
      const i = Math.floor((s * n) / samples), { force } = exact(bodies, i), scale = Math.hypot(...force);
      const error = Math.hypot(...force.map((f, axis) => f - forces[4 * i + axis])) / (scale || 1);
      mean += error / samples;
      worst = Math.max(worst, error);
    }
    const sorted = keys.every((key, i) => i === 0 || keys[i - 1] <= key);
    const total = state.bodies.reduce((sum, value, i) => (i % 4 === 3 ? sum + value : sum), 0);
    const massError = Math.abs(nodes[3] / total - 1), kept = Math.abs(weightedMass(bodies) / weightedMass(state.bodies) - 1);
    check(sorted && mean < maxMean && worst < maxWorst && massError < 1e-3 && kept < 1e-4,
      `${name}, n=${n}, theta=${theta}: force error mean ${(100 * mean).toFixed(3)}%, worst ${(100 * worst).toFixed(2)}%`
      + (sorted ? "" : ", NOT SORTED") + (massError < 1e-3 ? "" : `, root mass off by ${massError}`));
  };

  const checkExact = (name, state) => checkForces(name, state, 0.001, 1e-4, 1e-3);
  const checkApproximation = (name, state) => checkForces(name, state, 0.8, 0.015, 0.1);

  for (const n of [40, 256, 257, 5000]) await checkExact("galaxy", singleGalaxy(n));
  for (const n of [5000, 65537]) await checkApproximation("galaxy", singleGalaxy(n));
  await checkApproximation("collision", collidingGalaxies(200000));

  const line = (n, position) => {
    const bodies = new Float32Array(4 * n);
    for (let i = 0; i < n; i++) bodies.set([...position(i), 1], 4 * i);
    return { bodies, velocities: new Float32Array(4 * n) };
  };
  await checkExact("two bodies", line(2, (i) => [i, 0, 0]));
  await checkExact("three bodies", line(3, (i) => [i * i, i, 0]));
  // All in one place except for one, so almost every Morton code is the same
  await checkExact("coincident", line(501, (i) => (i < 500 ? [1, 1, 1] : [4, 1, 1])));

  // A galaxy has to start in equilibrium and keep its energy
  const state = singleGalaxy(8000), timeStep = 0.004, steps = 500;
  const before = energy(state.bodies, state.velocities, 0);
  check(Math.abs(before.virialRatio - 1) < 0.05, `galaxy starts in equilibrium: 2K/|W| = ${before.virialRatio.toFixed(3)}`);
  const simulation = await create(state, { timeStep });
  for (let i = 0; i < steps; i++) simulation.step();
  const after = energy(await simulation.read(simulation.bodies), await simulation.read(simulation.velocities), timeStep / 2);
  simulation.destroy();
  const drift = after.total / before.total - 1;
  check(Math.abs(drift) < 0.01, `energy drift after ${steps} steps: ${(100 * drift).toFixed(3)}%`);

  return { gpu: gpu.name, fallback: gpu.fallback, results };
}

// Median milliseconds per step on the GPU
export async function runBenchmark(counts, theta = 0.8) {
  const { device, name } = await getDevice(), times = {};
  for (const n of counts) {
    const simulation = await Simulation.create(device, {
      ...singleGalaxy(n), theta, squaredSoftening: SQUARED_SOFTENING, timeStep: 0.001,
    });
    const samples = [];
    for (let i = 0; i < 22; i++) {
      const start = performance.now();
      simulation.step();
      await device.queue.onSubmittedWorkDone();
      samples.push(performance.now() - start);
    }
    simulation.destroy();
    times[n] = samples.slice(2).sort((a, b) => a - b)[10];
  }
  return { gpu: name, times };
}
