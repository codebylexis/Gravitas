// Brute-force solver parallelized with OpenMP.

#include "ParticleSolverCPUParallel.h"

ParticleSolverCPUParallel::ParticleSolverCPUParallel(float timeStep, float squaredSoftening)
    : ParticleSolver(timeStep, squaredSoftening) {}

void ParticleSolverCPUParallel::updateParticlePositions(ParticleSystem *particles) {
    const int n = static_cast<int>(particles->size());
    const auto &positions = particles->getPositions();
    auto &forces = particles->getForces();
    bodies.load(*particles);

    // Every particle costs the same n-1 interactions, so a static split balances evenly
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        forces[i] = glm::vec4(gravity(bodies, glm::vec3(positions[i]), squaredSoftening), 0.f);
    }

    // Forces depend on every position, so they must all be ready before anything moves
    const float kickStep = nextKickStep();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        particles->updateParticlePosition(i, kickStep, timeStep);
    }
}
