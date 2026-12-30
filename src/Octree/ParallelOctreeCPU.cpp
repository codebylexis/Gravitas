// Multithreaded octree build for the CPU Barnes-Hut solver.
// See ParallelOctreeCPU.h for the two-tier layout.

#include "ParallelOctreeCPU.h"
#include <limits>

ParallelOctreeCPU::ParallelOctreeCPU(int n) : Octree(n), fatherDepth(0), totalTasks(1), firstTaskNode(0) {
    // Deepen the father tree while it stays smaller than the particle count. Depth 3
    // (512 tasks) is enough parallelism for any reasonable core count.
    while (fatherDepth < 3 && firstTaskNode + totalTasks * 9 < n) {
        firstTaskNode += totalTasks;
        totalTasks *= 8;
        fatherDepth++;
    }
    taskParents.resize(totalTasks);
}

void ParallelOctreeCPU::build(const ParticleSystem &particles) {
    while (!tryBuild(particles)) {
        grow();
    }
}

/**
 * Builds the tree in four phases:
 *   1. Subdivide the father tree down to fatherDepth.
 *   2. Group the particles by the father leaf (task) that contains them.
 *   3. Build every subtree in parallel, one thread per task.
 *   4. Propagate and prune: masses flow up from the subtrees into the father tree, then
 *      links are fixed from the top down.
 */
bool ParallelOctreeCPU::tryBuild(const ParticleSystem &particles) {
    float minX = std::numeric_limits<float>::max(), minY = minX, minZ = minX;
    float maxX = std::numeric_limits<float>::lowest(), maxY = maxX, maxZ = maxX;
    const int n = static_cast<int>(particles.size());

    #pragma omp parallel for reduction(min: minX, minY, minZ) reduction(max: maxX, maxY, maxZ)
    for (int i = 0; i < n; i++) {
        const glm::vec4 &pos = particles.getPositions()[i];
        minX = glm::min(minX, pos.x);
        minY = glm::min(minY, pos.y);
        minZ = glm::min(minZ, pos.z);
        maxX = glm::max(maxX, pos.x);
        maxY = glm::max(maxY, pos.y);
        maxZ = glm::max(maxZ, pos.z);
    }
    reset({minX, minY, minZ}, {maxX, maxY, maxZ});

    // Splitting nodes in index order fills the tree breadth-first, one level at a time
    fatherParents.clear();
    for (int i = 0; i < firstTaskNode; i++) {
        if (!subdivide(i, fatherParents)) return false;
    }

    assignParticlesToTasks(particles);
    if (!buildSubtrees(particles)) return false;

    propagate(fatherParents);
    prune(fatherParents);

    #pragma omp parallel for schedule(dynamic)
    for (int task = 0; task < totalTasks; task++) {
        prune(taskParents[task]);
    }
    return true;
}

/**
 * Counting sort of the particles by task: count, prefix sum, scatter.
 */
void ParallelOctreeCPU::assignParticlesToTasks(const ParticleSystem &particles) {
    const int n = static_cast<int>(particles.size());
    particleTask.resize(n);
    taskParticles.resize(n);
    taskOffsets.assign(totalTasks + 1, 0);

    // Finding the leaf of each particle is the expensive part, and is independent
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        int node = 0;
        for (int depth = 0; depth < fatherDepth; depth++) {
            node = getChildContaining(particles.getPositions()[i], node);
        }
        particleTask[i] = node - firstTaskNode;
    }

    for (const int task : particleTask) {
        taskOffsets[task + 1]++;
    }
    for (int task = 0; task < totalTasks; task++) {
        taskOffsets[task + 1] += taskOffsets[task];
    }

    std::vector<int> cursor(taskOffsets.begin(), taskOffsets.end() - 1);
    for (int i = 0; i < n; i++) {
        taskParticles[cursor[particleTask[i]]++] = i;
    }
}

/**
 * Builds and propagates every subtree. Scheduling is dynamic because occupancy is very
 * uneven: a dense cluster can leave one task with most of the particles.
 */
bool ParallelOctreeCPU::buildSubtrees(const ParticleSystem &particles) {
    std::atomic<bool> success{true};

    #pragma omp parallel for schedule(dynamic)
    for (int task = 0; task < totalTasks; task++) {
        std::vector<int> &parents = taskParents[task];
        parents.clear();

        for (int j = taskOffsets[task]; j < taskOffsets[task + 1] && success; j++) {
            const int id = taskParticles[j];
            if (!insert(particles.getPositions()[id], particles.getMasses()[id].x, firstTaskNode + task, parents)) {
                success = false;
            }
        }
        if (success) propagate(parents);
    }
    return success;
}
