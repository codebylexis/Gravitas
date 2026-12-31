#ifndef N_BODY_PARTICLESOLVERCPUSEQUENTIAL_H
#define N_BODY_PARTICLESOLVERCPUSEQUENTIAL_H

#include "Gravity.h"
#include "ParticleSolver.h"

// Brute force, O(n^2), on a single CPU thread. The reference implementation.
class ParticleSolverCPUSequential : public ParticleSolver {
public:
    ParticleSolverCPUSequential(float timeStep, float squaredSoftening);
    void updateParticlePositions(ParticleSystem *particles) override;
    bool usesGPU() const override { return false; }

private:
    Bodies bodies;
};

#endif //N_BODY_PARTICLESOLVERCPUSEQUENTIAL_H
