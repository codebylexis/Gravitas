// Linear bounding volume hierarchy (Karras, 2012): a binary tree over the particles in Morton
// order. All of its nodes are created in parallel in one dispatch.
//
// n particles give n - 1 internal nodes. Nodes are numbered with the internal ones first:
// 0 .. n-2 are internal, with 0 as the root, and n-1 .. 2n-2 are the particles.

struct Params { count: u32, theta: f32, squaredSoftening: f32, kickStep: f32, driftStep: f32 }
struct Topology { left: u32, right: u32, first: u32, last: u32, parent: u32 } // first and last particle
struct Box { low: vec3f, high: vec3f }
struct Node {
    centerOfMass: vec3f,
    mass: f32,
    squaredOpenDistance: f32, // farther than this, the node acts as a single body
    left: u32,                // first child, or first particle of a small node
    next: u32,                // node to visit after this subtree
    particles: u32,           // particles of a small node, 0 for the others
}
struct Dispatch { x: u32, y: u32, z: u32, length: atomic<u32> }
struct DispatchRead { x: u32, y: u32, z: u32, length: u32 }

const NONE = 0xffffffffu;

// Nodes with fewer particles are not opened any further: summing the particles directly is
// faster than visiting the nodes below
const SMALL_NODE = 8u;

override FRONTIER: u32 = 0u; // which half of `frontiers` is read; the other one is written

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> bodies: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> topology: array<Topology>;
@group(0) @binding(4) var<storage, read_write> leafParents: array<u32>;
@group(0) @binding(5) var<storage, read_write> rightAfter: array<u32>; // right child of the node split after particle i
@group(0) @binding(6) var<storage, read_write> visits: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> boxes: array<Box>;
@group(0) @binding(8) var<storage, read_write> nodes: array<Node>;
@group(0) @binding(9) var<storage, read_write> frontiers: array<u32>;
@group(0) @binding(10) var<storage, read> current: DispatchRead;
@group(0) @binding(11) var<storage, read_write> following: Dispatch;
@group(0) @binding(12) var<storage, read_write> finished: Dispatch;
@group(0) @binding(13) var<storage, read_write> leafNext: array<u32>;

// Length of the common prefix of two codes. Equal codes are told apart by their index.
fn commonPrefix(i: i32, j: i32) -> i32 {
    if (j < 0 || j >= i32(params.count)) { return -1; }
    let a = keys[i];
    let b = keys[j];
    if (a == b) { return 32 + i32(countLeadingZeros(u32(i ^ j))); }
    return i32(countLeadingZeros(a ^ b));
}

@compute @workgroup_size(64)
fn buildTree(@builtin(global_invocation_id) id: vec3u) {
    let leaves = params.count - 1u; // index of the first leaf
    if (id.x >= leaves) { return; }
    let i = i32(id.x);

    // Node i covers a range that starts or ends at particle i. It extends towards the
    // neighbour that shares the longer prefix.
    let direction = select(-1, 1, commonPrefix(i, i + 1) > commonPrefix(i, i - 1));
    let outside = commonPrefix(i, i - direction);
    var limit = 2;
    while (commonPrefix(i, i + limit * direction) > outside) { limit *= 2; }
    var length = 0;
    for (var step = limit / 2; step > 0; step /= 2) {
        if (commonPrefix(i, i + (length + step) * direction) > outside) { length += step; }
    }
    let j = i + length * direction;

    // The node splits where its prefix gets longer
    let prefix = commonPrefix(i, j);
    var split = 0;
    var step = length;
    loop {
        step = (step + 1) / 2;
        if (commonPrefix(i, i + (split + step) * direction) > prefix) { split += step; }
        if (step <= 1) { break; }
    }
    let middle = u32(i + split * direction + min(direction, 0));
    let first = u32(min(i, j));
    let last = u32(max(i, j));

    let left = select(middle, leaves + middle, first == middle);
    let right = select(middle + 1u, leaves + middle + 1u, last == middle + 1u);
    topology[i].left = left;
    topology[i].right = right;
    topology[i].first = first;
    topology[i].last = last;
    if (i == 0) { topology[i].parent = NONE; }
    if (left >= leaves) { leafParents[left - leaves] = id.x; } else { topology[left].parent = id.x; }
    if (right >= leaves) { leafParents[right - leaves] = id.x; } else { topology[right].parent = id.x; }
    rightAfter[middle] = right;
}

// Boxes and masses are computed from the bottom up. The usual method lets the second thread
// that reaches a node continue with it, but that thread must see what the first one wrote, and
// WebGPU does not guarantee it. Here the nodes that became ready are collected in a list (the
// frontier) and processed by the next dispatch, which does see all earlier writes.
fn arrive(parent: u32) {
    if (parent == NONE) { return; }
    if (atomicAdd(&visits[parent], 1u) == 1u) {
        frontiers[(1u - FRONTIER) * params.count + atomicAdd(&following.length, 1u)] = parent;
    }
}

@compute @workgroup_size(64)
fn startFrontier(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < params.count) { arrive(leafParents[id.x]); }
}

// Runs between two levels: sizes the next dispatch and empties the list that was just used
@compute @workgroup_size(1)
fn nextFrontier() {
    following.x = (atomicLoad(&following.length) + 63u) / 64u;
    following.y = 1u;
    following.z = 1u;
    atomicStore(&finished.length, 0u);
}

@compute @workgroup_size(64)
fn summarize(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= current.length) { return; }
    let leaves = params.count - 1u;
    let i = frontiers[FRONTIER * params.count + id.x];
    let links = topology[i];

    var low = vec3f(1e30);
    var high = vec3f(-1e30);
    var center: array<vec4f, 2>;
    for (var side = 0; side < 2; side++) {
        let child = select(links.left, links.right, side == 1);
        if (child >= leaves) {
            center[side] = bodies[child - leaves];
            low = min(low, center[side].xyz);
            high = max(high, center[side].xyz);
        } else {
            center[side] = vec4f(nodes[child].centerOfMass, nodes[child].mass);
            low = min(low, boxes[child].low);
            high = max(high, boxes[child].high);
        }
    }
    let mass = center[0].w + center[1].w;
    let centerOfMass = mix(center[0].xyz, center[1].xyz, center[1].w / mass);
    let size = high - low;
    // Same criterion as the CPU octree: s / theta, plus how far off-center the mass is
    let openDistance = max(size.x, max(size.y, size.z)) / params.theta + distance(centerOfMass, (low + high) * 0.5);

    boxes[i] = Box(low, high);
    nodes[i].centerOfMass = centerOfMass;
    nodes[i].mass = mass;
    nodes[i].squaredOpenDistance = openDistance * openDistance;
    let particles = links.last - links.first + 1u;
    let isSmall = particles <= SMALL_NODE;
    nodes[i].left = select(links.left, links.first, isSmall);
    nodes[i].particles = select(0u, particles, isSmall);
    arrive(links.parent);
}

// After a subtree that ends at particle `last`, the walk continues with the right child of
// the node that was split there (Prokopenko and Lebrun-Grandie, 2024)
fn nodeAfter(last: u32) -> u32 {
    if (last == params.count - 1u) { return NONE; }
    return rightAfter[last];
}

@compute @workgroup_size(64)
fn linkNodes(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.count) { return; }
    leafNext[id.x] = nodeAfter(id.x);
    if (id.x < params.count - 1u) { nodes[id.x].next = nodeAfter(topology[id.x].last); }
}
