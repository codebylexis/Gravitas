// Barnes-Hut forces with a stackless walk of the tree, and leapfrog integration

struct Params { count: u32, theta: f32, squaredSoftening: f32, kickStep: f32, driftStep: f32 }
struct Node {
    centerOfMass: vec3f,
    mass: f32,
    squaredOpenDistance: f32,
    left: u32,      // first child, or first particle of a small node
    next: u32,
    particles: u32, // particles of a small node, 0 for the others
}

const NONE = 0xffffffffu;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sortedBodies: array<vec4f>;
@group(0) @binding(2) var<storage, read> sortedVelocities: array<vec4f>;
@group(0) @binding(3) var<storage, read> nodes: array<Node>;
@group(0) @binding(4) var<storage, read> leafNext: array<u32>;
@group(0) @binding(5) var<storage, read_write> bodies: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> velocities: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> forces: array<vec4f>;

fn pull(offset: vec3f, mass: f32) -> vec3f {
    let inverse = inverseSqrt(dot(offset, offset) + params.squaredSoftening);
    return offset * (mass * inverse * inverse * inverse);
}

@compute @workgroup_size(64)
fn computeForces(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.count) { return; }
    let leaves = params.count - 1u;
    let position = sortedBodies[id.x].xyz;
    var force = vec3f(0.0);
    var i = 0u;
    while (i != NONE) {
        if (i >= leaves) {
            let body = sortedBodies[i - leaves];
            force += pull(body.xyz - position, body.w); // zero for the particle itself
            i = leafNext[i - leaves];
        } else {
            let node = nodes[i];
            let offset = node.centerOfMass - position;
            if (dot(offset, offset) > node.squaredOpenDistance) {
                force += pull(offset, node.mass);
                i = node.next;
            } else if (node.particles > 0u) {
                for (var j = node.left; j < node.left + node.particles; j++) {
                    force += pull(sortedBodies[j].xyz - position, sortedBodies[j].w);
                }
                i = node.next;
            } else {
                i = node.left;
            }
        }
    }
    forces[id.x] = vec4f(force, 0.0);
}

// Moves the particles, which also copies them back in sorted order
@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.count) { return; }
    let velocity = sortedVelocities[id.x].xyz + forces[id.x].xyz * params.kickStep;
    velocities[id.x] = vec4f(velocity, sortedVelocities[id.x].w);
    bodies[id.x] = vec4f(sortedBodies[id.x].xyz + velocity * params.driftStep, sortedBodies[id.x].w);
}
