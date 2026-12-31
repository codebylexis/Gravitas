// Fast multipole solver: compute the forces with cell-cell interactions, then integrate.

#include "ParticleSolverFastMultipole.h"
#include <omp.h>

ParticleSolverFastMultipole::ParticleSolverFastMultipole(float timeStep, float squaredSoftening, float theta)
    : ParticleSolver(timeStep, squaredSoftening), multipole(theta, omp_get_max_threads()) {}

void ParticleSolverFastMultipole::updateParticlePositions(ParticleSystem *particles) {
    const int n = static_cast<int>(particles->size());

    multipole.computeForces(*particles, squaredSoftening);

    const float kickStep = nextKickStep();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        particles->updateParticlePosition(i, kickStep, timeStep);
    }
}
