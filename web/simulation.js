// N-body simulation on the GPU: every step sorts the particles, builds a bounding volume
// hierarchy and walks it for each particle. The CPU only records commands.

const DIGIT_BITS = 4, KEY_BITS = 30, BLOCK = 256, NONE = 0xffffffff;

async function loadShader(device, name) {
  const response = await fetch(new URL(`shaders/${name}.wgsl`, import.meta.url));
  if (!response.ok) throw new Error(`Could not load the shader ${name}`);
  return device.createShaderModule({ label: name, code: await response.text() });
}

export class Simulation {
  // bodies: x, y, z, mass per particle. velocities: x, y, z, kind. At least two particles.
  static async create(device, { bodies, velocities, theta, squaredSoftening, timeStep }) {
    const simulation = new Simulation();
    Object.assign(simulation, { device, theta, squaredSoftening, timeStep, count: bodies.length / 4, started: false });
    const [sort, bvh, forces] = await Promise.all(["sort", "bvh", "forces"].map((name) => loadShader(device, name)));
    simulation.createBuffers(bodies, velocities);
    simulation.createPasses(sort, bvh, forces);
    return simulation;
  }

  createBuffers(bodies, velocities) {
    const n = this.count;
    const { STORAGE, COPY_SRC, COPY_DST, INDIRECT, UNIFORM } = GPUBufferUsage;
    this.owned = [];
    const buffer = (size, usage = STORAGE | COPY_SRC | COPY_DST) => {
      const result = this.device.createBuffer({ size, usage });
      this.owned.push(result);
      return result;
    };
    const filled = (data, usage) => {
      const result = buffer(data.byteLength, usage);
      this.device.queue.writeBuffer(result, 0, data);
      return result;
    };
    this.makeUniform = (values) => filled(new Uint32Array(values), UNIFORM | COPY_DST);

    // The counts of every digit and block, followed by the levels of their scan
    this.scanLevels = [];
    let length = (1 << DIGIT_BITS) * Math.ceil(n / BLOCK), offset = 0;
    while (true) {
      this.scanLevels.push({ offset, length });
      offset += length;
      if (length <= BLOCK) break;
      length = Math.ceil(length / BLOCK);
    }

    this.params = buffer(32, UNIFORM | COPY_DST);
    this.bodies = filled(bodies);
    this.velocities = filled(velocities);
    this.sortedBodies = buffer(16 * n);
    this.sortedVelocities = buffer(16 * n);
    this.forces = buffer(16 * n);
    this.keys = [buffer(4 * n), buffer(4 * n)];
    this.values = [buffer(4 * n), buffer(4 * n)];
    this.counts = buffer(4 * offset);
    this.bounds = buffer(24);
    this.emptyBounds = filled(new Int32Array([1, 1, 1, -1, -1, -1].map((v) => (v > 0 ? 0x7fffffff : -0x80000000))));
    this.topology = buffer(20 * n);
    this.leafParents = buffer(4 * n);
    this.leafNext = buffer(4 * n);
    this.rightAfter = buffer(4 * n);
    this.visits = buffer(4 * n);
    this.boxes = buffer(32 * n);
    this.nodes = buffer(32 * n);
    this.frontiers = buffer(8 * n);
    this.dispatches = [0, 1].map(() => buffer(16, STORAGE | COPY_SRC | COPY_DST | INDIRECT));
  }

  // Lists the dispatches of one step, in order
  createPasses(sort, bvh, forces) {
    const n = this.count;
    this.passes = [];
    const pipelines = new Map();
    const add = (module, entryPoint, bindings, size, constants = {}) => {
      const key = module.label + entryPoint + JSON.stringify(constants);
      if (!pipelines.has(key)) {
        pipelines.set(key, this.device.createComputePipeline({
          label: entryPoint, layout: "auto", compute: { module, entryPoint, constants },
        }));
      }
      const pipeline = pipelines.get(key);
      const bindGroup = this.device.createBindGroup({
        label: entryPoint,
        layout: pipeline.getBindGroupLayout(0),
        entries: Object.entries(bindings).map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } })),
      });
      this.passes.push({ pipeline, bindGroup, ...(size instanceof GPUBuffer ? { indirect: size } : { groups: size }) });
    };
    const groups = (invocations, size) => Math.ceil(invocations / size);
    const { params, bodies, velocities, sortedBodies, sortedVelocities, keys, values, counts, bounds } = this;

    add(sort, "boundingBox", { 0: params, 2: bodies, 4: bounds }, groups(n, BLOCK));
    add(sort, "mortonCodes", { 0: params, 2: bodies, 4: bounds, 5: keys[0], 6: values[0] }, groups(n, 64));

    const levels = this.scanLevels;
    for (let shift = 0, from = 0; shift < KEY_BITS; shift += DIGIT_BITS, from = 1 - from) {
      const step = this.makeUniform([shift, 0, 0, 0]);
      add(sort, "countDigits", { 0: params, 1: step, 5: keys[from], 9: counts }, groups(n, BLOCK));
      for (let i = 0; i < levels.length - 1; i++) {
        const scan = this.makeUniform([0, levels[i].offset, levels[i].length, levels[i + 1].offset]);
        add(sort, "scanUp", { 1: scan, 9: counts }, groups(levels[i].length, BLOCK));
      }
      for (let i = levels.length - 1; i >= 0; i--) {
        const parent = i + 1 < levels.length ? levels[i + 1].offset : NONE;
        const scan = this.makeUniform([0, levels[i].offset, levels[i].length, parent]);
        add(sort, "scanDown", { 1: scan, 9: counts }, groups(levels[i].length, BLOCK));
      }
      add(sort, "scatter", {
        0: params, 1: step, 5: keys[from], 6: values[from], 7: keys[1 - from], 8: values[1 - from], 9: counts,
      }, groups(n, BLOCK));
    }
    // An even number of passes leaves the result where it started
    add(sort, "rearrange", {
      0: params, 2: bodies, 3: velocities, 6: values[0], 10: sortedBodies, 11: sortedVelocities,
    }, groups(n, 64));

    const { topology, leafParents, leafNext, rightAfter, visits, boxes, nodes, frontiers, dispatches } = this;
    add(bvh, "buildTree", { 0: params, 1: keys[0], 3: topology, 4: leafParents, 5: rightAfter }, groups(n - 1, 64));

    // Each level of the tree adds at least one bit to the common prefix, which bounds its height.
    // Once the root is done the remaining dispatches are empty.
    const height = KEY_BITS + Math.ceil(Math.log2(n)) + 1;
    add(bvh, "startFrontier", { 0: params, 4: leafParents, 6: visits, 9: frontiers, 11: dispatches[0] },
      groups(n, 64), { FRONTIER: 1 });
    for (let level = 0; level < height; level++) {
      const from = level % 2;
      add(bvh, "nextFrontier", { 11: dispatches[from], 12: dispatches[1 - from] }, 1);
      add(bvh, "summarize", {
        0: params, 2: sortedBodies, 3: topology, 6: visits, 7: boxes, 8: nodes, 9: frontiers,
        10: dispatches[from], 11: dispatches[1 - from],
      }, dispatches[from], { FRONTIER: from });
    }
    add(bvh, "linkNodes", { 0: params, 3: topology, 5: rightAfter, 8: nodes, 13: leafNext }, groups(n, 64));

    add(forces, "computeForces", { 0: params, 1: sortedBodies, 3: nodes, 4: leafNext, 7: this.forces }, groups(n, 64));
    add(forces, "integrate", {
      0: params, 1: sortedBodies, 2: sortedVelocities, 5: bodies, 6: velocities, 7: this.forces,
    }, groups(n, 64));
  }

  step() {
    // Leapfrog: velocities stay half a step ahead of positions, so the first kick is half as long
    const kickStep = this.started ? this.timeStep : this.timeStep / 2;
    this.started = true;
    const params = new DataView(new ArrayBuffer(32));
    params.setUint32(0, this.count, true);
    [this.theta, this.squaredSoftening, kickStep, this.timeStep].forEach((v, i) => params.setFloat32(4 + 4 * i, v, true));
    this.device.queue.writeBuffer(this.params, 0, params);

    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.emptyBounds, 0, this.bounds, 0, 24);
    encoder.clearBuffer(this.visits);
    for (const dispatch of this.dispatches) encoder.clearBuffer(dispatch);
    const pass = encoder.beginComputePass();
    for (const { pipeline, bindGroup, groups, indirect } of this.passes) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      if (indirect) pass.dispatchWorkgroupsIndirect(indirect, 0);
      else pass.dispatchWorkgroups(groups);
    }
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  // Copies a buffer back to the CPU, for the tests
  async read(source, ArrayType = Float32Array) {
    const staging = this.device.createBuffer({ size: source.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, staging, 0, source.size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const result = new ArrayType(staging.getMappedRange().slice(0));
    staging.destroy();
    return result;
  }

  destroy() {
    for (const buffer of this.owned) buffer.destroy();
  }
}
