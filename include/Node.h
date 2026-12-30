#ifndef NODE_H
#define NODE_H

#include <glm/glm.hpp>

// A single node of the Barnes-Hut octree.
//
// The field order is chosen so the struct has the same 48-byte layout in C++ and in
// a std430 shader storage buffer: each vec3 is followed by a scalar that fills the
// padding the GPU would otherwise insert. The shaders declare the same struct.
//
// "next" enables a stackless tree walk: after finishing with a leaf (or a node that
// was approximated as a single body), jump to `next` instead of popping a stack.
struct alignas(16) Node {
    float mass = -1.f;           // total mass; <= 0 means the node holds no particles
    int firstChild = -1;         // index of the first child; < 0 means this is a leaf
    int next = -1;               // node to visit after this subtree; < 0 ends the walk
    float maxX = 0.f;            // upper corner of the bounding box, packed into the gaps
    glm::vec3 centerOfMass{0.f};
    float maxY = 0.f;
    glm::vec3 minBoundary{0.f};  // lower corner of the bounding box
    float maxZ = 0.f;

    bool isLeaf() const { return firstChild < 0; }
    bool isOccupied() const { return mass > 0.f; }

    glm::vec3 getMaxBoundary() const { return {maxX, maxY, maxZ}; }
    glm::vec3 getCenter() const { return (minBoundary + getMaxBoundary()) * 0.5f; }

    // Turns this node into an empty leaf covering the given box
    void reset(const glm::vec3 &minB, const glm::vec3 &maxB, int nextNode) {
        mass = -1.f;
        firstChild = -1;
        next = nextNode;
        minBoundary = minB;
        maxX = maxB.x;
        maxY = maxB.y;
        maxZ = maxB.z;
    }
};

static_assert(sizeof(Node) == 48, "Node must match the std430 layout used by the shaders");

#endif //NODE_H
