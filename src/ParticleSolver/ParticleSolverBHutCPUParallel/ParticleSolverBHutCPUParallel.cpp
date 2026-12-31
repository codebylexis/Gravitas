// Parallel Barnes-Hut solver. The sort, the tree build, the forces and the integration are
// all spread over the CPU cores with OpenMP.

#include "ParticleSolverBHutCPUParallel.h"
#include <omp.h>

ParticleSolverBHutCPUParallel::ParticleSolverBHutCPUParallel(float timeStep, float squaredSoftening, float theta)
    : ParticleSolver(timeStep, squaredSoftening), octree(theta, omp_get_max_threads()) {}

void ParticleSolverBHutCPUParallel::updateParticlePositions(ParticleSystem *particles) {
    const int n = static_cast<int>(particles->size());

    octree.build(*particles);
    octree.computeForces(*particles, squaredSoftening);

    const float kickStep = nextKickStep();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        particles->updateParticlePosition(i, kickStep, timeStep);
    }
}
