#ifndef N_BODY_PARTICLESOLVERCPUPARALLEL_H
#define N_BODY_PARTICLESOLVERCPUPARALLEL_H

#include "Gravity.h"
#include "ParticleSolver.h"

// Brute force, O(n^2), on all CPU cores with OpenMP.
class ParticleSolverCPUParallel : public ParticleSolver {
public:
    ParticleSolverCPUParallel(float timeStep, float squaredSoftening);
    void updateParticlePositions(ParticleSystem *particles) override;
    bool usesGPU() const override { return false; }

private:
    Bodies bodies;
};

#endif //N_BODY_PARTICLESOLVERCPUPARALLEL_H
