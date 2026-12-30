// Sequential Barnes-Hut octree implementation.
// See Octree.h for a description of the overall algorithm.

#include "Octree.h"
#include "Gravity.h"
#include <limits>
#include <stdexcept>

namespace {
    // theta^2, where theta = 0.5 is the Barnes-Hut opening angle
    constexpr float kSquaredTheta = 0.25f;

    // Particles closer than 1e-3 are merged into one leaf instead of being separated
    constexpr float kMergeSquaredDistance = 1e-6f;

    // Splits allowed while separating one pair of particles. Far from the origin float
    // precision can run out before the pair separates; this stops the descent.
    constexpr int kMaxSplitsPerInsert = 32;
}

Octree::Octree(int n) : nodes(static_cast<size_t>(n) * 4 + 1024) {}

void Octree::build(const ParticleSystem &particles) {
    while (!tryBuild(particles)) {
        grow();
    }
}

bool Octree::tryBuild(const ParticleSystem &particles) {
    glm::vec3 minB(std::numeric_limits<float>::max());
    glm::vec3 maxB(std::numeric_limits<float>::lowest());
    for (size_t i = 0; i < particles.size(); i++) {
        const glm::vec3 pos(particles.getPositions()[i]);
        minB = glm::min(minB, pos);
        maxB = glm::max(maxB, pos);
    }

    reset(minB, maxB);
    parents.clear();

    for (size_t i = 0; i < particles.size(); i++) {
        if (!insert(particles.getPositions()[i], particles.getMasses()[i].x, 0, parents)) {
            return false;
        }
    }

    propagate(parents);
    prune(parents);
    return true;
}

void Octree::reset(const glm::vec3 &minB, const glm::vec3 &maxB) {
    nodes[0].reset(minB, maxB, -1);
    nodeCount = 1;
}

void Octree::grow() {
    if (nodes.size() > static_cast<size_t>(std::numeric_limits<int>::max()) / 4) {
        throw std::runtime_error("The octree needs more nodes than can be indexed");
    }
    nodes.resize(nodes.size() * 2);
}

/**
 * Returns the child of node i whose octant contains pos.
 * The octant is a 3-bit index: bit0=x, bit1=y, bit2=z, where a set bit means the
 * coordinate is in the lower half.
 */
int Octree::getChildContaining(const glm::vec3 &pos, int i) const {
    const glm::vec3 center = nodes[i].getCenter();
    const int octant = (pos.x < center.x) | (pos.y < center.y) << 1 | (pos.z < center.z) << 2;
    return nodes[i].firstChild + octant;
}

/**
 * Splits node i into 8 empty leaves. Siblings are chained through `next`, and the
 * last one continues to wherever the parent would have gone.
 */
bool Octree::subdivide(int i, std::vector<int> &parents) {
    const int firstChild = nodeCount.fetch_add(8, std::memory_order_relaxed);
    if (static_cast<size_t>(firstChild) + 8 > nodes.size()) {
        return false;
    }

    Node &node = nodes[i];
    node.firstChild = firstChild;
    parents.push_back(i);

    const glm::vec3 low = node.minBoundary;
    const glm::vec3 mid = node.getCenter();
    const glm::vec3 high = node.getMaxBoundary();

    for (int j = 0; j < 8; j++) {
        const glm::bvec3 lowerHalf(j & 1, j & 2, j & 4);
        const int next = j < 7 ? firstChild + j + 1 : node.next;
        nodes[firstChild + j].reset(glm::mix(mid, low, lowerHalf), glm::mix(high, mid, lowerHalf), next);
    }
    return true;
}

/**
 * Inserts a particle into the subtree rooted at `root`. Average O(log n).
 *
 * After descending to a leaf there are two cases:
 *   1. Empty leaf    — store the particle there.
 *   2. Occupied leaf — split it until the two particles fall in different octants,
 *                      or merge them if they are practically coincident.
 */
bool Octree::insert(const glm::vec3 &pos, float mass, int root, std::vector<int> &parents) {
    int i = root;
    while (!nodes[i].isLeaf()) {
        i = getChildContaining(pos, i);
    }

    if (!nodes[i].isOccupied()) {
        nodes[i].centerOfMass = pos;
        nodes[i].mass = mass;
        return true;
    }

    const glm::vec3 otherPos = nodes[i].centerOfMass;
    const float otherMass = nodes[i].mass;
    const glm::vec3 separation = otherPos - pos;
    const bool coincident = glm::dot(separation, separation) < kMergeSquaredDistance;

    for (int splits = 0; !coincident && splits < kMaxSplitsPerInsert; splits++) {
        if (!subdivide(i, parents)) {
            return false;
        }
        const int child = getChildContaining(pos, i);
        const int otherChild = getChildContaining(otherPos, i);

        if (child != otherChild) {
            nodes[child].centerOfMass = pos;
            nodes[child].mass = mass;
            nodes[otherChild].centerOfMass = otherPos;
            nodes[otherChild].mass = otherMass;
            return true;
        }
        i = child;
    }

    nodes[i].mass = mass + otherMass;
    nodes[i].centerOfMass = (pos * mass + otherPos * otherMass) / nodes[i].mass;
    return true;
}

/**
 * Accumulates mass and center of mass bottom-up. Parents were recorded top-down, so
 * walking the list backwards always finishes the children first.
 */
void Octree::propagate(const std::vector<int> &parents) {
    for (auto it = parents.rbegin(); it != parents.rend(); ++it) {
        Node &parent = nodes[*it];
        glm::vec3 weightedPosition(0.f);
        float mass = 0.f;

        for (int j = 0; j < 8; j++) {
            const Node &child = nodes[parent.firstChild + j];
            if (!child.isOccupied()) continue;
            weightedPosition += child.centerOfMass * child.mass;
            mass += child.mass;
        }

        parent.mass = mass;
        if (mass > 0.f) {
            parent.centerOfMass = weightedPosition / mass;
        }
    }
}

/**
 * Unlinks empty nodes: each parent points at its first occupied child and occupied
 * siblings are chained directly. Must run top-down, because the last child inherits
 * the parent's already corrected `next`.
 */
void Octree::prune(const std::vector<int> &parents) {
    for (const int parentIndex : parents) {
        Node &parent = nodes[parentIndex];
        const int children = parent.firstChild;
        int last = -1;

        parent.firstChild = -1;
        for (int j = children; j < children + 8; j++) {
            if (!nodes[j].isOccupied()) continue;
            if (last < 0) {
                parent.firstChild = j;
            } else {
                nodes[last].next = j;
            }
            last = j;
        }
        if (last >= 0) {
            nodes[last].next = parent.next;
        }
    }
}

/**
 * Walks the tree without a stack. A node is treated as a single body when it is a leaf
 * or when it looks small enough from here: s^2 < theta^2 * d^2, with s the longest side
 * of its box and d the distance to its center of mass.
 */
glm::vec3 Octree::computeGravityForce(const glm::vec3 &pos, float squaredSoftening) const {
    glm::vec3 force(0.f);
    int i = 0;

    while (i >= 0) {
        const Node &node = nodes[i];
        const glm::vec3 size = node.getMaxBoundary() - node.minBoundary;
        const float longestSide = glm::max(glm::max(size.x, size.y), size.z);
        const glm::vec3 offset = node.centerOfMass - pos;
        const float squaredDistance = glm::dot(offset, offset);

        if (node.isLeaf() || longestSide * longestSide < kSquaredTheta * squaredDistance) {
            // A distance of zero means the leaf is the particle itself
            if (node.isOccupied() && squaredDistance > 0.f) {
                force += gravity(offset, node.mass, squaredSoftening);
            }
            i = node.next;
        } else {
            i = node.firstChild;
        }
    }
    return force;
}
