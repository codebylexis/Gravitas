#ifndef N_BODY_PARTICLESOLVERBHUTCPUPARALLEL_H
#define N_BODY_PARTICLESOLVERBHUTCPUPARALLEL_H

#include "Octree.h"
#include "ParticleSolver.h"

// Barnes-Hut, O(n log n), on all CPU cores with OpenMP.
class ParticleSolverBHutCPUParallel : public ParticleSolver {
public:
    ParticleSolverBHutCPUParallel(float timeStep, float squaredSoftening, float theta);
    void updateParticlePositions(ParticleSystem *particles) override;
    bool usesGPU() const override { return false; }

private:
    Octree octree;
};

#endif //N_BODY_PARTICLESOLVERBHUTCPUPARALLEL_H
