#ifndef N_BODY_PARTICLESOLVERFASTMULTIPOLE_H
#define N_BODY_PARTICLESOLVERFASTMULTIPOLE_H

#include "FastMultipole.h"
#include "ParticleSolver.h"

// Fast multipole method, O(n), on all CPU cores with OpenMP.
class ParticleSolverFastMultipole : public ParticleSolver {
public:
    ParticleSolverFastMultipole(float timeStep, float squaredSoftening, float theta);
    void updateParticlePositions(ParticleSystem *particles) override;
    bool usesGPU() const override { return false; }

private:
    FastMultipole multipole;
};

#endif //N_BODY_PARTICLESOLVERFASTMULTIPOLE_H
