// GPU octree build for the Barnes-Hut solver.
//
// A frame runs: bounding box (parallel reduction) → expand the father tree level by level
// → count particles per task → prefix sum to get each task's slice → scatter particle
// indices → insert into subtrees → propagate masses upward → prune empty nodes.
// Every dispatch is followed by a memory barrier, since each phase reads what the
// previous one wrote.

#include "ParallelOctreeGPU.h"
#include <utility>
#include <glm/glm.hpp>
#include "Node.h"

namespace {
    constexpr int kReductionBlock = 1024;     // BLOCK_SIZE in boundingBoxPass1/2.glsl
    constexpr int kPrefixSumBlock = 2048;     // BLOCK_ELEMENTS in prefixSum.glsl
    constexpr int kNodesPerParticle = 20;     // NODES_PER_PARTICLE in insertParticles.glsl and pruneSubtrees.glsl

    // The prefix sum runs two passes, so it handles up to 2048^2 tasks. 8^7 is the
    // deepest level that fits.
    constexpr int kMaxDepth = 7;

    int blocks(int count, int blockSize) {
        return (count + blockSize - 1) / blockSize;
    }
}

ParallelOctreeGPU::ParallelOctreeGPU(int n)
    : totalParticles(n),
      boundingBoxPass1("ComputeShaders/boundingBoxPass1.glsl"),
      boundingBoxPass2("ComputeShaders/boundingBoxPass2.glsl"),
      resetOctree("ComputeShaders/resetOctree.glsl"),
      resetTasks("ComputeShaders/resetTasks.glsl"),
      expandOctree("ComputeShaders/expandOctree.glsl"),
      countParticlesPerTask("ComputeShaders/countParticlesPerTask.glsl"),
      prefixSum("ComputeShaders/prefixSum.glsl"),
      addBlockSums("ComputeShaders/addBlockSums.glsl"),
      distributeParticles("ComputeShaders/distributeParticles.glsl"),
      insertParticles("ComputeShaders/insertParticles.glsl"),
      propagateFather("ComputeShaders/propagateFatherOctree.glsl"),
      pruneFather("ComputeShaders/pruneFather.glsl"),
      pruneSubtrees("ComputeShaders/pruneSubtrees.glsl")
{
    // Deepen the father tree until there are fewer than ~2 particles per task, which is
    // the point where extra depth stops buying parallelism
    while (maxDepth < kMaxDepth && n >= 2 * totalTasks) {
        totalTasks *= 8;
        fatherTreeNodes += totalTasks;
        maxDepth++;
    }

    const GLsizeiptr boundsSize = sizeof(glm::vec4) * 2 * blocks(n, kReductionBlock);
    const GLsizeiptr subTreeNodes = static_cast<GLsizeiptr>(n) * kNodesPerParticle;

    boundsBufferA.create(boundsSize, nullptr, GL_DYNAMIC_COPY);
    boundsBufferB.create(boundsSize, nullptr, GL_DYNAMIC_COPY);
    nodesBuffer.create(sizeof(Node) * (fatherTreeNodes + subTreeNodes), nullptr, GL_DYNAMIC_COPY);
    tasksBuffer.create(sizeof(glm::ivec2) * totalTasks, nullptr, GL_DYNAMIC_COPY);
    particleOffsetsBuffer.create(sizeof(glm::ivec2) * n, nullptr, GL_DYNAMIC_COPY);
    blockSumsBuffer.create(sizeof(int) * blocks(totalTasks, kPrefixSumBlock), nullptr, GL_DYNAMIC_COPY);
    taskParticlesBuffer.create(sizeof(int) * n, nullptr, GL_DYNAMIC_COPY);
    subTreeParentsBuffer.create(sizeof(int) * subTreeNodes, nullptr, GL_DYNAMIC_COPY);
    subTreeNodeCountsBuffer.create(sizeof(int) * totalTasks, nullptr, GL_DYNAMIC_COPY);
    subTreeParentCountsBuffer.create(sizeof(int) * totalTasks, nullptr, GL_DYNAMIC_COPY);

    nodesBuffer.bindBase(5);
    tasksBuffer.bindBase(9);
    particleOffsetsBuffer.bindBase(10);
    blockSumsBuffer.bindBase(11);
    taskParticlesBuffer.bindBase(12);
    subTreeParentsBuffer.bindBase(13);
    subTreeNodeCountsBuffer.bindBase(14);
    subTreeParentCountsBuffer.bindBase(15);
}

/**
 * Parallel reduction. The first pass writes one min/max pair per work group; the second
 * pass repeats on its own output until a single pair is left.
 */
void ParallelOctreeGPU::computeBoundingBox() {
    boundsBufferA.bindBase(6);
    boundingBoxPass1.use();
    boundingBoxPass1.setInt("numParticles", totalParticles);
    boundingBoxPass1.dispatch(totalParticles, kReductionBlock);

    const OpenGLBuffer *input = &boundsBufferA;
    const OpenGLBuffer *output = &boundsBufferB;
    boundingBoxPass2.use();
    for (int items = blocks(totalParticles, kReductionBlock); items > 1; items = blocks(items, kReductionBlock)) {
        input->bindBase(6);
        output->bindBase(7);
        boundingBoxPass2.setInt("numInputItems", items);
        boundingBoxPass2.dispatch(items, kReductionBlock);
        std::swap(input, output);
    }

    // The next shaders read the final pair from binding 6
    input->bindBase(6);
    resetOctree.use();
    resetOctree.dispatch(1, 1);
}

void ParallelOctreeGPU::build() {
    resetTasks.use();
    resetTasks.setInt("totalTasks", totalTasks);
    resetTasks.dispatch(totalTasks, 256);

    expandTree();
    assignParticlesToTasks();

    // One thread per task inserts that task's particles into its own slice of the node
    // array, so no two threads ever write to the same node
    insertParticles.use();
    insertParticles.setInt("totalTasks", totalTasks);
    insertParticles.setInt("fatherTreeNodes", fatherTreeNodes);
    insertParticles.dispatch(totalTasks, 256);

    propagate();
    prune();
}

/**
 * Subdivides the father tree one level per dispatch. No particles are involved yet.
 */
void ParallelOctreeGPU::expandTree() {
    int levelStart = 0;
    int levelSize = 1;
    expandOctree.use();
    for (int level = 0; level < maxDepth; level++) {
        expandOctree.setInt("levelStart", levelStart);
        expandOctree.setInt("levelSize", levelSize);
        expandOctree.dispatch(levelSize, 256);
        levelStart += levelSize;
        levelSize *= 8;
    }
}

/**
 * Groups the particle indices by task: count, prefix sum, scatter.
 */
void ParallelOctreeGPU::assignParticlesToTasks() {
    countParticlesPerTask.use();
    countParticlesPerTask.setInt("totalTasks", totalTasks);
    countParticlesPerTask.setInt("totalParticles", totalParticles);
    countParticlesPerTask.setInt("maxDepth", maxDepth);
    countParticlesPerTask.dispatch(totalParticles, 256);

    // Prefix sum inside each block of tasks, then over the block totals
    const int taskBlocks = blocks(totalTasks, kPrefixSumBlock);
    prefixSum.use();
    prefixSum.setInt("N", totalTasks);
    prefixSum.setBool("secondPass", false);
    prefixSum.dispatch(totalTasks, kPrefixSumBlock);
    prefixSum.setInt("N", taskBlocks);
    prefixSum.setBool("secondPass", true);
    prefixSum.dispatch(taskBlocks, kPrefixSumBlock);

    addBlockSums.use();
    addBlockSums.setInt("N", totalTasks);
    addBlockSums.dispatch(totalTasks, 1024);

    distributeParticles.use();
    distributeParticles.setInt("totalParticles", totalParticles);
    distributeParticles.setInt("totalTasks", totalTasks);
    distributeParticles.dispatch(totalParticles, 256);
}

/**
 * Accumulates masses up the father tree, one level per dispatch, starting just above the
 * tasks. (Each task already propagated its own subtree during insertion.)
 */
void ParallelOctreeGPU::propagate() {
    int levelSize = totalTasks / 8;
    int levelStart = fatherTreeNodes - totalTasks - levelSize;
    propagateFather.use();
    for (int level = maxDepth - 1; level >= 0; level--) {
        propagateFather.setInt("levelStart", levelStart);
        propagateFather.setInt("levelSize", levelSize);
        propagateFather.dispatch(levelSize, 256);
        levelSize /= 8;
        levelStart -= levelSize;
    }
}

/**
 * Unlinks empty nodes, top-down: the links of a level depend on the level above
 * having been corrected first. The subtrees are independent and go last.
 */
void ParallelOctreeGPU::prune() {
    int levelStart = 0;
    int levelSize = 1;
    pruneFather.use();
    for (int level = 0; level < maxDepth; level++) {
        pruneFather.setInt("levelStart", levelStart);
        pruneFather.setInt("levelSize", levelSize);
        pruneFather.dispatch(levelSize, 256);
        levelStart += levelSize;
        levelSize *= 8;
    }

    pruneSubtrees.use();
    pruneSubtrees.setInt("totalTasks", totalTasks);
    pruneSubtrees.dispatch(totalTasks, 256);
}
