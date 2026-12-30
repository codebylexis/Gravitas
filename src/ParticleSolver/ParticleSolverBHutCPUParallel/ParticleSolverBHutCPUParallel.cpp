// Parallel Barnes-Hut solver. The tree build, the force pass and the integration are all
// spread over the CPU cores with OpenMP.

#include "ParticleSolverBHutCPUParallel.h"

ParticleSolverBHutCPUParallel::ParticleSolverBHutCPUParallel(float timeStep, float squaredSoftening, int n)
    : ParticleSolver(timeStep, squaredSoftening), octree(n) {}

void ParticleSolverBHutCPUParallel::updateParticlePositions(ParticleSystem *particles) {
    const int n = static_cast<int>(particles->size());

    octree.build(*particles);

    // Dynamic scheduling because the cost of a tree walk varies a lot: particles in dense
    // regions descend much deeper than isolated ones
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n; i++) {
        const glm::vec3 position(particles->getPositions()[i]);
        particles->getForces()[i] = glm::vec4(octree.computeGravityForce(position, squaredSoftening), 0.f);
    }

    const float kickStep = nextKickStep();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        particles->updateParticlePosition(i, kickStep, timeStep);
    }
}
