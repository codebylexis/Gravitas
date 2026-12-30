#ifndef OCTREE_H
#define OCTREE_H

#include <atomic>
#include <vector>
#include "Node.h"
#include "ParticleSystem.h"

// Sequential Barnes-Hut octree for 3-D N-body simulation.
//
// Each frame build() reconstructs the tree from scratch:
//   1. reset      — the root becomes an empty leaf spanning all particles
//   2. insert     — particles are added one by one, splitting occupied leaves
//   3. propagate  — bottom-up pass accumulating mass and center of mass
//   4. prune      — empty nodes are unlinked so the traversal never visits them
//
// Nodes come from one flat array. If it fills up, the build is abandoned, the array
// is doubled and the tree is rebuilt, so no particle distribution can overflow it.
class Octree {
public:
    explicit Octree(int n);
    virtual ~Octree() = default;

    virtual void build(const ParticleSystem &particles);

    // Net gravitational acceleration at pos, using the Barnes-Hut approximation
    glm::vec3 computeGravityForce(const glm::vec3 &pos, float squaredSoftening) const;

protected:
    std::vector<Node> nodes;
    std::atomic<int> nodeCount{0};  // atomic because parallel builders share the array

    void reset(const glm::vec3 &minB, const glm::vec3 &maxB);
    void grow();
    int getChildContaining(const glm::vec3 &pos, int i) const;

    // `parents` records every node that gets split, in top-down order.
    // Both functions return false if the node array is full.
    bool subdivide(int i, std::vector<int> &parents);
    bool insert(const glm::vec3 &pos, float mass, int root, std::vector<int> &parents);

    void propagate(const std::vector<int> &parents);
    void prune(const std::vector<int> &parents);

private:
    std::vector<int> parents;
    bool tryBuild(const ParticleSystem &particles);
};

#endif //OCTREE_H
