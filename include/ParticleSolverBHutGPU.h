#ifndef N_BODY_PARTICLESOLVERBHUTGPU_H
#define N_BODY_PARTICLESOLVERBHUTGPU_H

#include "ComputeShader.h"
#include "ParallelOctreeGPU.h"
#include "ParticleSolver.h"

// Barnes-Hut, O(n log n), entirely on the GPU.
class ParticleSolverBHutGPU : public ParticleSolver {
public:
    ParticleSolverBHutGPU(float timeStep, float squaredSoftening, int n, float theta);
    void updateParticlePositions(ParticleSystem *particles) override;
    bool usesGPU() const override { return true; }

private:
    float theta;
    ParallelOctreeGPU octree;
    ComputeShader positionCalculator, forceCalculator;
};

#endif //N_BODY_PARTICLESOLVERBHUTGPU_H
