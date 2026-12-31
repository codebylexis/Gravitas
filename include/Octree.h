#ifndef OCTREE_H
#define OCTREE_H

#include <cstdint>
#include <vector>
#include "Gravity.h"
#include "ParticleSystem.h"

// Barnes-Hut octree for the CPU solvers, built from particles sorted in Morton order.
//
// After sorting, the particles of any octree cell are contiguous in memory. A node is then
// just a range of particles, and splitting it means finding where the next three bits of the
// Morton code change. No particle is ever inserted, so nothing needs a lock.
//
// Forces are computed for groups of nearby particles. The tree is walked once per group to
// collect everything that acts on it, and the resulting lists are evaluated with SIMD.
class Octree {
public:
    struct Node {
        glm::vec3 centerOfMass;
        float mass;
        // Second moments of the mass around the center of mass: sum of m * d_i * d_j
        float xx, yy, zz, xy, xz, yz;
        glm::vec3 low, high;        // box around the particles, tighter than the octree cell
        float squaredOpenDistance;  // farther than this, the node acts as a single body
        int begin, end;             // range of particles
        int firstChild, childCount; // no children for a leaf

        int size() const { return end - begin; }
        bool isLeaf() const { return childCount == 0; }
    };

    // theta is the opening angle; zero gives the exact sum. threads limits the parallelism.
    // Without quadrupoles, distant nodes are plain point masses: faster, but less accurate.
    // Nodes are split until they have at most leafSize particles, or at most sparseLeafSize if
    // they are much larger than the cells that most particles are in.
    Octree(float theta, int threads, bool quadrupoles = true, int leafSize = 16, int sparseLeafSize = 16);

    // Rebuilds the tree. The particles are reordered.
    void build(ParticleSystem &particles);

    // Writes the acceleration of every particle. Requires a tree built from its current state.
    void computeForces(ParticleSystem &particles, float squaredSoftening) const;

    // Breadth-first, so the children of a node always come after it
    const std::vector<Node> &getNodes() const { return nodes; }
    // First node of each level, plus the end
    const std::vector<int> &getLevels() const { return levels; }
    const Bodies &getBodies() const { return bodies; }

private:
    struct InteractionLists;

    float theta;
    int threads;
    bool quadrupoles;
    int leafSize, sparseLeafSize;
    std::vector<Node> nodes;         // breadth-first, so each level is contiguous
    std::vector<int> levels;
    std::vector<int> groups;         // nodes whose particles share one tree walk
    Bodies bodies;

    std::vector<uint64_t> codes, codesBuffer;
    std::vector<int> order, orderBuffer;

    void sortParticles(ParticleSystem &particles);
    int findTypicalDepth() const;
    void splitNodes();
    void computeMoments(Node &node) const;
    void findGroups();
    void walk(const Node &group, InteractionLists &lists) const;
};

#endif //OCTREE_H
