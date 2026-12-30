#version 430 core

// Accumulates mass and center of mass for one level of the father tree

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

uniform int levelStart;
uniform int levelSize;

void main(){
    const int index = int(gl_GlobalInvocationID.x);
    if (index >= levelSize) return;

    const int parent = levelStart + index;
    vec3 weightedPosition = vec3(0.0);
    float mass = 0.0;
    for (int j = 0; j < 8; j++) {
        const int child = nodes[parent].firstChild + j;
        if (nodes[child].mass <= 0.0) continue;
        weightedPosition += nodes[child].centerOfMass * nodes[child].mass;
        mass += nodes[child].mass;
    }

    nodes[parent].mass = mass;
    if (mass > 0.0) {
        nodes[parent].centerOfMass = weightedPosition / mass;
    }
}
