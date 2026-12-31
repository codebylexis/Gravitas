#version 430 core

// Builds one subtree per thread. Each task owns a slice of the node array proportional to
// its particle count, so threads never write to the same node.

layout(local_size_x = 256) in;

#define NODES_PER_PARTICLE 20          // must match ParallelOctreeGPU.cpp
#define MAX_SPLITS_PER_INSERT 16       // splits allowed while separating two particles
#define MERGE_SQUARED_DISTANCE 1e-6    // closer particles are merged into one leaf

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

struct Task {
    int root;           // father tree leaf this task hangs from, -1 if it has no particles
    int totalParticles; // particle count, turned into an inclusive prefix sum by prefixSum.glsl
};

layout(std430, binding=9) buffer tasksBuffer
{
    Task tasks[];
};

layout(std430, binding=0) readonly buffer positionsBuffer
{
    vec4 positions[];
};

layout(std430, binding=3) readonly buffer massesBuffer
{
    vec4 masses[];
};

layout(std430, binding=12) readonly buffer taskParticlesBuffer
{
    int taskParticles[];
};

layout(std430, binding=13) buffer subTreeParentsBuffer
{
    int subTreeParents[]; // split nodes of each subtree, in top-down order
};

layout(std430, binding=14) buffer subTreeNodeCountsBuffer
{
    int subTreeNodeCounts[];
};

layout(std430, binding=15) buffer subTreeParentCountsBuffer
{
    int subTreeParentCounts[];
};

uniform int totalTasks;
uniform int fatherTreeNodes;

// Slice of the node array owned by this thread
int sliceStart;
int sliceSize;

// Child of node i whose octant contains pos. A set bit means the lower half (x, y, z).
int getChildContaining(vec3 pos, int i){
    const vec3 maxBoundary = vec3(nodes[i].maxX, nodes[i].maxY, nodes[i].maxZ);
    const vec3 center = (nodes[i].minBoundary + maxBoundary) * 0.5;
    const ivec3 lower = ivec3(lessThan(pos, center));
    return nodes[i].firstChild + (lower.x | (lower.y << 1) | (lower.z << 2));
}

// Splits node i into 8 empty leaves. Returns false if the slice is full.
bool subdivide(int i, int taskId){
    if (subTreeNodeCounts[taskId] + 8 > sliceSize) return false;

    const int firstChild = fatherTreeNodes + sliceStart + subTreeNodeCounts[taskId];
    subTreeNodeCounts[taskId] += 8;

    subTreeParents[sliceStart + subTreeParentCounts[taskId]] = i;
    subTreeParentCounts[taskId]++;

    nodes[i].firstChild = firstChild;

    const vec3 low = nodes[i].minBoundary;
    const vec3 high = vec3(nodes[i].maxX, nodes[i].maxY, nodes[i].maxZ);
    const vec3 mid = (low + high) * 0.5;

    for (int j = 0; j < 8; j++) {
        const bvec3 lowerHalf = bvec3((j & 1) != 0, (j & 2) != 0, (j & 4) != 0);
        const vec3 childMax = mix(high, mid, lowerHalf);
        // Siblings are chained; the last one continues where the parent would have gone
        const int next = j < 7 ? firstChild + j + 1 : nodes[i].next;
        nodes[firstChild + j] = Node(-1.0, -1, next, childMax.x, vec3(0.0), childMax.y, mix(mid, low, lowerHalf), childMax.z);
    }
    return true;
}

void insert(vec3 pos, float mass, int root, int taskId){
    int i = root;
    while (nodes[i].firstChild >= 0) {
        i = getChildContaining(pos, i);
    }

    // Empty leaf: store the particle here
    if (nodes[i].mass <= 0.0) {
        nodes[i].centerOfMass = pos;
        nodes[i].mass = mass;
        return;
    }

    // Occupied leaf: split it until the two particles fall in different octants
    const vec3 otherPos = nodes[i].centerOfMass;
    const float otherMass = nodes[i].mass;
    const vec3 separation = otherPos - pos;

    if (dot(separation, separation) >= MERGE_SQUARED_DISTANCE) {
        for (int splits = 0; splits < MAX_SPLITS_PER_INSERT; splits++) {
            if (!subdivide(i, taskId)) break;

            const int child = getChildContaining(pos, i);
            const int otherChild = getChildContaining(otherPos, i);
            if (child != otherChild) {
                nodes[child].centerOfMass = pos;
                nodes[child].mass = mass;
                nodes[otherChild].centerOfMass = otherPos;
                nodes[otherChild].mass = otherMass;
                return;
            }
            i = child;
        }
    }

    // Too close to separate, or no nodes left: keep both as a single body
    nodes[i].mass = mass + otherMass;
    // The offset form is exact for identical positions; a weighted average can round away from
    // them, and then the particles attract themselves
    nodes[i].centerOfMass = otherPos + (pos - otherPos) * (mass / (mass + otherMass));
}

// Accumulates mass and center of mass bottom-up inside the subtree
void propagate(int taskId){
    for (int p = subTreeParentCounts[taskId] - 1; p >= 0; p--) {
        const int parent = subTreeParents[sliceStart + p];
        vec3 weightedPosition = vec3(0.0);
        float mass = 0.0;
        for (int j = 0; j < 8; j++) {
            const int child = nodes[parent].firstChild + j;
            if (nodes[child].mass <= 0.0) continue;
            weightedPosition += nodes[child].centerOfMass * nodes[child].mass;
            mass += nodes[child].mass;
        }
        nodes[parent].mass = mass;
        nodes[parent].centerOfMass = weightedPosition / mass;
    }
}

void main(){
    const int taskId = int(gl_GlobalInvocationID.x);
    if (taskId >= totalTasks) return;

    subTreeNodeCounts[taskId] = 0;
    subTreeParentCounts[taskId] = 0;

    const int root = tasks[taskId].root;
    if (root < 0) return; // no particles in this task

    const int firstParticle = taskId > 0 ? tasks[taskId - 1].totalParticles : 0;
    const int lastParticle = tasks[taskId].totalParticles;
    sliceStart = firstParticle * NODES_PER_PARTICLE;
    sliceSize = (lastParticle - firstParticle) * NODES_PER_PARTICLE;

    for (int p = firstParticle; p < lastParticle; p++) {
        const int id = taskParticles[p];
        insert(positions[id].xyz, masses[id].x, root, taskId);
    }

    propagate(taskId);
}
