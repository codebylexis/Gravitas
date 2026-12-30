#ifndef N_BODY_PARTICLESOLVERBHUTCPUPARALLEL_H
#define N_BODY_PARTICLESOLVERBHUTCPUPARALLEL_H

#include "ParallelOctreeCPU.h"
#include "ParticleSolver.h"

// Barnes-Hut, O(n log n), on all CPU cores with OpenMP.
class ParticleSolverBHutCPUParallel : public ParticleSolver {
public:
    ParticleSolverBHutCPUParallel(float timeStep, float squaredSoftening, int n);
    void updateParticlePositions(ParticleSystem *particles) override;
    bool usesGPU() const override { return false; }

private:
    ParallelOctreeCPU octree;
};

#endif //N_BODY_PARTICLESOLVERBHUTCPUPARALLEL_H
