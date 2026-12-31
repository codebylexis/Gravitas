#version 430 core

// Barnes-Hut force evaluation — GPU compute shader
//
// Each invocation handles one particle.  The octree was built on the GPU
// (see ParallelOctreeGPU.cpp) and lives in nodesBuffer.
//
// Traversal (stackless linked-list walk):
//   Start at root (i=0). At each node:
//     - Compute s (longest bounding-box side) and d^2 (distance to particle).
//     - Approximate if leaf OR s^2 < theta^2 * d^2  (node looks point-like).
//       Then jump to node.next (pre-linked sibling/ancestor — no stack needed).
//     - Otherwise descend into node.firstChild.
//
// Optimisation: the top four tree levels are copied to shared memory once per work group,
// because every thread visits them. That is 1 + 8 + 64 + 512 = 585 nodes, or 28 KB, which
// fits in the 32 KB of shared memory that every OpenGL 4.3 driver must provide.

#define BLOCK_SIZE 1024
#define CACHED_NODES 585

layout(local_size_x = BLOCK_SIZE) in;

uniform float squaredSoftening; // epsilon^2, softens the force at r -> 0 (Plummer softening)
uniform float squaredTheta;     // theta is the opening angle
uniform int numParticles;
uniform int fatherTreeNodes;    // size of the father tree, which may be smaller than the cache

// Same layout as Node.h
struct Node{
    float mass;         // <= 0 when empty
    int firstChild;     // < 0 for a leaf
    int next;           // node to visit after this subtree
    float maxX;
    vec3 centerOfMass;
    float maxY;
    vec3 minBoundary;
    float maxZ;
};

layout(std430, binding=5) buffer nodesBuffer
{
    Node nodes[];
};

layout(std430, binding=0) readonly buffer positionsBuffer
{
    vec4 positions[];
};

layout(std430, binding=4) writeonly buffer forcesBuffer
{
    vec4 forces[];
};

shared Node cachedNodes[CACHED_NODES];

void main() {
    const uint index = gl_GlobalInvocationID.x;
    const uint localId = gl_LocalInvocationID.x;
    const int cacheSize = min(CACHED_NODES, fatherTreeNodes);

    if (localId < cacheSize) {
        cachedNodes[localId] = nodes[localId];
    }
    memoryBarrierShared();
    barrier();

    if (index >= numParticles) return;

    const float G = 1.0;
    const vec3 position = positions[index].xyz;
    vec3 force = vec3(0.0);
    int i = 0;

    while (i >= 0) {
        Node node;
        if (i < cacheSize) node = cachedNodes[i];
        else node = nodes[i];

        const vec3 size = vec3(node.maxX, node.maxY, node.maxZ) - node.minBoundary;
        const float longestSide = max(max(size.x, size.y), size.z);
        const vec3 offset = node.centerOfMass - position;
        const float squaredDistance = dot(offset, offset);

        if (node.firstChild < 0 || longestSide * longestSide < squaredTheta * squaredDistance) {
            // A distance of zero means the leaf is the particle itself
            if (node.mass > 0.0 && squaredDistance > 0.0) {
                const float invDistance = inversesqrt(squaredDistance + squaredSoftening);
                force += offset * (G * node.mass * invDistance * invDistance * invDistance);
            }
            i = node.next;
        }
        else {
            i = node.firstChild;
        }
    }

    forces[index] = vec4(force, 0.0);
}
