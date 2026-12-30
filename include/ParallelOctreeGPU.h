#ifndef PARALLELOCTREEGPU_H
#define PARALLELOCTREEGPU_H

#include <memory>
#include "ComputeShader.h"
#include "OpenGLBuffer.h"

// Octree built by compute shaders, using the same two tiers as ParallelOctreeCPU: a fully
// subdivided father tree whose leaves are the tasks, plus one subtree per task.
// All the data stays in GPU buffers; the CPU only sets uniforms and dispatch sizes.
class ParallelOctreeGPU {
public:
    explicit ParallelOctreeGPU(int n);

    // Computes the bounding box of all particles, leaves it at binding 6, and resets the root
    void computeBoundingBox();

    // Builds the tree. computeBoundingBox() must have run first.
    void build();

    int getFatherTreeNodes() const { return fatherTreeNodes; }

private:
    int totalParticles;
    int maxDepth = 0;         // levels below the root in the father tree
    int totalTasks = 1;       // leaves of the father tree: 8^maxDepth
    int fatherTreeNodes = 1;  // all nodes of the father tree

    OpenGLBuffer boundsBufferA, boundsBufferB, nodesBuffer, tasksBuffer, particleOffsetsBuffer,
        blockSumsBuffer, taskParticlesBuffer, subTreeParentsBuffer, subTreeNodeCountsBuffer,
        subTreeParentCountsBuffer;

    ComputeShader boundingBoxPass1, boundingBoxPass2, resetOctree, resetTasks, expandOctree,
        countParticlesPerTask, prefixSum, addBlockSums, distributeParticles, insertParticles,
        propagateFather, pruneFather, pruneSubtrees;

    void expandTree();
    void assignParticlesToTasks();
    void propagate();
    void prune();
};

#endif //PARALLELOCTREEGPU_H
