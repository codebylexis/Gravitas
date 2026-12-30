#version 430 core

// Unlinks the empty nodes of every subtree, one subtree per thread

layout(local_size_x = 256) in;

#define NODES_PER_PARTICLE 20 // must match ParallelOctreeGPU.cpp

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

layout(std430, binding=13) buffer subTreeParentsBuffer
{
    int subTreeParents[];
};

layout(std430, binding=15) buffer subTreeParentCountsBuffer
{
    int subTreeParentCounts[];
};

uniform int totalTasks;

// Links parent -> first occupied child, chains the occupied siblings, and sends the last
// one to wherever the parent continues
void prune(int parent){
    const int children = nodes[parent].firstChild;
    int first = -1;
    int last = -1;
    for (int child = children; child < children + 8; child++) {
        if (nodes[child].mass <= 0.0) continue;
        if (first < 0) {
            first = child;
        } else {
            nodes[last].next = child;
        }
        last = child;
    }
    nodes[parent].firstChild = first;
    if (last >= 0) {
        nodes[last].next = nodes[parent].next;
    }
}

void main(){
    const int taskId = int(gl_GlobalInvocationID.x);
    if (taskId >= totalTasks) return;

    // Parents are stored top-down, the order pruning needs
    const int firstParticle = taskId > 0 ? tasks[taskId - 1].totalParticles : 0;
    for (int p = 0; p < subTreeParentCounts[taskId]; p++) {
        prune(subTreeParents[firstParticle * NODES_PER_PARTICLE + p]);
    }
}
