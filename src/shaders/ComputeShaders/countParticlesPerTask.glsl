#version 430 core

// Finds the task (father tree leaf) of each particle and counts the particles per task

layout(local_size_x = 256) in;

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

layout(std430, binding=0) buffer positionsBuffer
{
    vec4 positions[];
};

layout(std430, binding=10) buffer particleOffsetsBuffer
{
    ivec2 particleOffsets[]; // .x = position inside the task's slice, .y = node index
};

uniform int totalParticles;
uniform int maxDepth;
uniform int totalTasks;

// Child of node i whose octant contains pos. A set bit means the lower half (x, y, z).
int getChildContaining(vec3 pos, int i){
    const vec3 maxBoundary = vec3(nodes[i].maxX, nodes[i].maxY, nodes[i].maxZ);
    const vec3 center = (nodes[i].minBoundary + maxBoundary) * 0.5;
    const ivec3 lower = ivec3(lessThan(pos, center));
    return nodes[i].firstChild + (lower.x | (lower.y << 1) | (lower.z << 2));
}

void main() {
    const uint index = gl_GlobalInvocationID.x;
    if (index >= totalParticles) return;

    int i = 0;
    for (int depth = 0; depth < maxDepth; depth++) {
        i = getChildContaining(positions[index].xyz, i);
    }

    // The leaves are totalTasks consecutive nodes, so the modulo gives each a unique id
    const int taskId = i % totalTasks;
    particleOffsets[index] = ivec2(atomicAdd(tasks[taskId].totalParticles, 1), i);
    tasks[taskId].root = i; // every thread that gets here writes the same value
}
