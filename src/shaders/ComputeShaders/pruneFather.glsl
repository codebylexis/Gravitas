#version 430 core

// Unlinks the empty nodes of one level of the father tree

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
    const int index = int(gl_GlobalInvocationID.x);
    if (index >= levelSize) return;
    prune(levelStart + index);
}
