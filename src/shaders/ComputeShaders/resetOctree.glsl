#version 430 core

// Turns the root into an empty leaf spanning the bounding box of all particles

layout(local_size_x = 1) in;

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

layout(std430, binding=6) buffer boundsBuffer
{
    vec4 bounds[]; // [min, max]
};

void main() {
    nodes[0] = Node(-1.0, -1, -1, bounds[1].x, vec3(0.0), bounds[1].y, bounds[0].xyz, bounds[1].z);
}
