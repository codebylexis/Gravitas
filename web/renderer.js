// Draws the particles straight from the simulation's GPU buffers

const HDR = "rgba16float", BLUR_HEIGHT = 270, FIELD_OF_VIEW = Math.PI / 4;

export class Renderer {
  static async create(device, canvas) {
    const renderer = new Renderer();
    const response = await fetch(new URL("shaders/render.wgsl", import.meta.url));
    const module = device.createShaderModule({ label: "render", code: await response.text() });
    const context = canvas.getContext("webgpu"), format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format });
    Object.assign(renderer, { device, canvas, context, yaw: 0.6, pitch: 0.45, distance: 9 });

    const additive = { srcFactor: "one", dstFactor: "one" };
    const pipeline = (vertex, fragment, target, topology = "triangle-list", constants = {}) => device.createRenderPipeline({
      label: fragment, layout: "auto", primitive: { topology },
      vertex: { module, entryPoint: vertex }, fragment: { module, entryPoint: fragment, targets: [target], constants },
    });
    renderer.particles = pipeline("particleVertex", "particleFragment",
      { format: HDR, blend: { color: additive, alpha: additive } }, "triangle-strip");
    renderer.shrink = pipeline("screenVertex", "shrink", { format: HDR });
    renderer.blurs = [1, 0].map((horizontal) => pipeline("screenVertex", "blur", { format: HDR }, "triangle-list", { HORIZONTAL: horizontal }));
    renderer.combine = pipeline("screenVertex", "combine", { format });
    renderer.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
    renderer.camera = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    return renderer;
  }

  setSimulation(simulation) {
    this.count = simulation.count;
    this.particleBindings = this.device.createBindGroup({
      layout: this.particles.getBindGroupLayout(0),
      entries: [this.camera, simulation.bodies, simulation.velocities].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  resize() {
    const scale = Math.min(window.devicePixelRatio, 2), limit = this.device.limits.maxTextureDimension2D;
    const width = Math.max(1, Math.min(limit, Math.round(this.canvas.clientWidth * scale)));
    const height = Math.max(1, Math.min(limit, Math.round(this.canvas.clientHeight * scale)));
    if (this.scene && width === this.canvas.width && height === this.canvas.height) return;
    Object.assign(this.canvas, { width, height });

    for (const texture of [this.scene, ...(this.small ?? [])]) texture?.destroy();
    const texture = (size) => this.device.createTexture({
      size, format: HDR, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.scene = texture([width, height]);
    this.small = [0, 1].map(() => texture([Math.max(1, Math.round((width * BLUR_HEIGHT) / height)), BLUR_HEIGHT]));

    const bind = (pipeline, image, glow) => this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 3, resource: this.sampler },
        { binding: 4, resource: image.createView() },
        ...(glow ? [{ binding: 5, resource: glow.createView() }] : []),
      ],
    });
    this.screenPasses = [
      [this.shrink, bind(this.shrink, this.scene), this.small[0]],
      [this.blurs[0], bind(this.blurs[0], this.small[0]), this.small[1]],
      [this.blurs[1], bind(this.blurs[1], this.small[1]), this.small[0]],
      [this.combine, bind(this.combine, this.scene, this.small[0]), null],
    ];
  }

  updateCamera() {
    // Orbits the origin. The disks lie in the xy plane, so z points up.
    const { yaw, pitch, distance } = this;
    const forward = [-Math.cos(pitch) * Math.sin(yaw), Math.cos(pitch) * Math.cos(yaw), -Math.sin(pitch)];
    const right = [Math.cos(yaw), Math.sin(yaw), 0];
    const up = [Math.sin(pitch) * -Math.sin(yaw), Math.sin(pitch) * Math.cos(yaw), Math.cos(pitch)];
    const focal = 1 / Math.tan(FIELD_OF_VIEW / 2), aspect = this.canvas.width / this.canvas.height;
    const near = distance * 0.01, far = distance * 10, depth = far / (far - near);

    const matrix = [];
    for (let axis = 0; axis < 3; axis++) {
      matrix.push((right[axis] * focal) / aspect, up[axis] * focal, forward[axis] * depth, forward[axis]);
    }
    matrix.push(0, 0, (distance - near) * depth, distance);

    // With more particles, each one is smaller and carries less light
    const crowding = Math.min(Math.max(20000 / this.count, 0.02), 20) ** (1 / 3), radius = 8.66 * 0.0035 * crowding;
    const minimumSize = (1.5 * 2) / (this.canvas.height * focal);
    this.device.queue.writeBuffer(this.camera, 0, new Float32Array([
      ...matrix, ...right.map((v) => v * radius), 0.38 * Math.min(crowding, 1.6), ...up.map((v) => v * radius), minimumSize,
    ]));
  }

  draw() {
    this.resize();
    this.updateCamera();
    const encoder = this.device.createCommandEncoder();
    const pass = (view, pipeline, bindings, vertices, instances = 1) => {
      const render = encoder.beginRenderPass({
        colorAttachments: [{ view, loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }],
      });
      render.setPipeline(pipeline);
      render.setBindGroup(0, bindings);
      render.draw(vertices, instances);
      render.end();
    };
    pass(this.scene.createView(), this.particles, this.particleBindings, 4, this.count);
    for (const [pipeline, bindings, target] of this.screenPasses) {
      pass((target ?? this.context.getCurrentTexture()).createView(), pipeline, bindings, 3);
    }
    this.device.queue.submit([encoder.finish()]);
  }
}
