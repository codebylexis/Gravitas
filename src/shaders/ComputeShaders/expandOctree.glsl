#version 430 core

// Splits every node of one father tree level into 8 empty leaves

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

    const int i = levelStart + index;
    const int firstChild = levelStart + levelSize + 8 * index;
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
}
