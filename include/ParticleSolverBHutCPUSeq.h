#ifndef N_BODY_PARTICLESOLVERBHUTCPUSEQ_H
#define N_BODY_PARTICLESOLVERBHUTCPUSEQ_H

#include "Octree.h"
#include "ParticleSolver.h"

// Barnes-Hut, O(n log n), on a single CPU thread.
class ParticleSolverBHutCPUSeq : public ParticleSolver {
public:
    ParticleSolverBHutCPUSeq(float timeStep, float squaredSoftening, float theta);
    void updateParticlePositions(ParticleSystem *particles) override;
    bool usesGPU() const override { return false; }

private:
    Octree octree;
};

#endif //N_BODY_PARTICLESOLVERBHUTCPUSEQ_H
