// Morton codes and radix sort. Sorting 30-bit codes takes 8 passes of 4 bits; each pass
// counts the digits of every block of 256 keys, scans the counts, and scatters the keys.

struct Params { count: u32, theta: f32, squaredSoftening: f32, kickStep: f32, driftStep: f32 }
struct Pass { shift: u32, offset: u32, length: u32, parentOffset: u32 }

const BLOCK = 256u;
const NONE = 0xffffffffu;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<uniform> step: Pass;
@group(0) @binding(2) var<storage, read_write> bodies: array<vec4f>;     // position, mass
@group(0) @binding(3) var<storage, read_write> velocities: array<vec4f>; // velocity, kind
@group(0) @binding(4) var<storage, read_write> bounds: array<atomic<i32>, 6>;
@group(0) @binding(5) var<storage, read_write> keys: array<u32>;
@group(0) @binding(6) var<storage, read_write> values: array<u32>;
@group(0) @binding(7) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(8) var<storage, read_write> valuesOut: array<u32>;
@group(0) @binding(9) var<storage, read_write> counts: array<u32>;
@group(0) @binding(10) var<storage, read_write> sortedBodies: array<vec4f>;
@group(0) @binding(11) var<storage, read_write> sortedVelocities: array<vec4f>;

// Maps floats to integers with the same order, because WebGPU only has integer atomics.
// The mapping is its own inverse.
fn ordered(bits: vec3i) -> vec3i { return bits ^ ((bits >> vec3u(31u)) & vec3i(0x7fffffff)); }

var<workgroup> localLow: array<vec3f, BLOCK>;
var<workgroup> localHigh: array<vec3f, BLOCK>;

// Bounding box of all particles. Each work group reduces its own part first, so that the
// shared atomics are touched once per group.
@compute @workgroup_size(BLOCK)
fn boundingBox(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32) {
    let position = bodies[min(id.x, params.count - 1u)].xyz;
    localLow[local] = position;
    localHigh[local] = position;
    for (var half = BLOCK / 2u; half > 0u; half /= 2u) {
        workgroupBarrier();
        if (local < half) {
            localLow[local] = min(localLow[local], localLow[local + half]);
            localHigh[local] = max(localHigh[local], localHigh[local + half]);
        }
    }
    if (local == 0u) {
        let low = ordered(bitcast<vec3i>(localLow[0]));
        let high = ordered(bitcast<vec3i>(localHigh[0]));
        for (var axis = 0u; axis < 3u; axis++) {
            atomicMin(&bounds[axis], low[axis]);
            atomicMax(&bounds[axis + 3u], high[axis]);
        }
    }
}

// Inserts two zero bits before each of the lowest 10 bits
fn spreadBits(value: vec3u) -> vec3u {
    var v = value;
    v = (v | (v << vec3u(16u))) & vec3u(0x030000ffu);
    v = (v | (v << vec3u(8u))) & vec3u(0x0300f00fu);
    v = (v | (v << vec3u(4u))) & vec3u(0x030c30c3u);
    return (v | (v << vec3u(2u))) & vec3u(0x09249249u);
}

@compute @workgroup_size(64)
fn mortonCodes(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.count) { return; }
    let low = bitcast<vec3f>(ordered(vec3i(atomicLoad(&bounds[0]), atomicLoad(&bounds[1]), atomicLoad(&bounds[2]))));
    let high = bitcast<vec3f>(ordered(vec3i(atomicLoad(&bounds[3]), atomicLoad(&bounds[4]), atomicLoad(&bounds[5]))));
    let extent = high - low;
    let side = max(max(extent.x, extent.y), max(extent.z, 1e-20));
    let cell = vec3u(clamp((bodies[id.x].xyz - low) / side * 1024.0, vec3f(0.0), vec3f(1023.0)));
    let bits = spreadBits(cell);
    keys[id.x] = (bits.x << 2u) | (bits.y << 1u) | bits.z;
    values[id.x] = id.x;
}

// For each digit, one bit per key of the block that has it
var<workgroup> digitMasks: array<array<atomic<u32>, 8>, 16>;

fn blockCount() -> u32 { return (params.count + BLOCK - 1u) / BLOCK; }

@compute @workgroup_size(BLOCK)
fn countDigits(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32,
               @builtin(workgroup_id) group: vec3u) {
    if (id.x < params.count) {
        let digit = (keys[id.x] >> step.shift) & 15u;
        atomicOr(&digitMasks[digit][local / 32u], 1u << (local % 32u));
    }
    workgroupBarrier();
    if (local < 16u) {
        var total = 0u;
        for (var word = 0u; word < 8u; word++) { total += countOneBits(atomicLoad(&digitMasks[local][word])); }
        // Grouped by digit first, so that a scan of the whole array gives the final positions
        counts[local * blockCount() + group.x] = total;
    }
}

var<workgroup> sums: array<u32, BLOCK>;

// Turns `sums` into an inclusive prefix sum
fn scanLocal(local: u32) {
    for (var half = 1u; half < BLOCK; half *= 2u) {
        workgroupBarrier();
        // The upper half of each segment adds the last value of the lower half
        if ((local & half) != 0u) { sums[local] += sums[(local | (half - 1u)) - half]; }
    }
    workgroupBarrier();
}

fn loadBlock(index: u32, local: u32) {
    if (index < step.length) { sums[local] = counts[step.offset + index]; } else { sums[local] = 0u; }
}

// Writes the total of each block one level up
@compute @workgroup_size(BLOCK)
fn scanUp(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32,
          @builtin(workgroup_id) group: vec3u) {
    loadBlock(id.x, local);
    scanLocal(local);
    if (local == 0u) { counts[step.parentOffset + group.x] = sums[BLOCK - 1u]; }
}

// Exclusive prefix sum of each block, starting from the sum of the blocks before it
@compute @workgroup_size(BLOCK)
fn scanDown(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32,
            @builtin(workgroup_id) group: vec3u) {
    loadBlock(id.x, local);
    scanLocal(local);
    if (id.x >= step.length) { return; }
    var sum = 0u;
    if (step.parentOffset != NONE) { sum = counts[step.parentOffset + group.x]; }
    if (local > 0u) { sum += sums[local - 1u]; }
    counts[step.offset + id.x] = sum;
}

@compute @workgroup_size(BLOCK)
fn scatter(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32,
           @builtin(workgroup_id) group: vec3u) {
    let inside = id.x < params.count;
    var key = 0u;
    if (inside) { key = keys[id.x]; }
    let digit = (key >> step.shift) & 15u;
    if (inside) { atomicOr(&digitMasks[digit][local / 32u], 1u << (local % 32u)); }
    workgroupBarrier();
    if (!inside) { return; }

    // Keys with the same digit keep their order: count those before this one in the block
    var rank = countOneBits(atomicLoad(&digitMasks[digit][local / 32u]) & ((1u << (local % 32u)) - 1u));
    for (var word = 0u; word < local / 32u; word++) { rank += countOneBits(atomicLoad(&digitMasks[digit][word])); }
    let target_ = counts[digit * blockCount() + group.x] + rank;
    keysOut[target_] = key;
    valuesOut[target_] = values[id.x];
}

@compute @workgroup_size(64)
fn rearrange(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.count) { return; }
    sortedBodies[id.x] = bodies[values[id.x]];
    sortedVelocities[id.x] = velocities[values[id.x]];
}
