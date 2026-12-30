#ifndef PARALLELOCTREECPU_H
#define PARALLELOCTREECPU_H

#include "Octree.h"

// Octree built by several threads. The tree is split into two tiers:
//   * A shallow "father" tree, always fully subdivided. Each of its leaves is a task.
//   * One subtree per task, containing the particles inside that leaf.
// A subtree is built by a single thread, so inserting particles needs no locks. The
// only shared state is the atomic counter that hands out nodes.
class ParallelOctreeCPU : public Octree {
public:
    explicit ParallelOctreeCPU(int n);
    void build(const ParticleSystem &particles) override;

private:
    int fatherDepth;         // levels below the root in the father tree
    int totalTasks;          // leaves of the father tree: 8^fatherDepth
    int firstTaskNode;       // the leaves are nodes [firstTaskNode, firstTaskNode + totalTasks)

    std::vector<int> fatherParents;             // internal nodes of the father tree
    std::vector<std::vector<int>> taskParents;  // internal nodes of each subtree

    // Particles grouped by task: task t owns taskParticles[taskOffsets[t] .. taskOffsets[t+1])
    std::vector<int> particleTask;
    std::vector<int> taskOffsets;
    std::vector<int> taskParticles;

    bool tryBuild(const ParticleSystem &particles);
    void assignParticlesToTasks(const ParticleSystem &particles);
    bool buildSubtrees(const ParticleSystem &particles);
};

#endif //PARALLELOCTREECPU_H
