// Brute-force solver parallelized with OpenMP.

#include "ParticleSolverCPUParallel.h"
#include "Gravity.h"

ParticleSolverCPUParallel::ParticleSolverCPUParallel(float timeStep, float squaredSoftening)
    : ParticleSolver(timeStep, squaredSoftening) {}

void ParticleSolverCPUParallel::updateParticlePositions(ParticleSystem *particles) {
    const int n = static_cast<int>(particles->size());
    const auto &positions = particles->getPositions();
    const auto &masses = particles->getMasses();
    auto &forces = particles->getForces();

    // Every particle costs the same n-1 interactions, so a static split balances evenly
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        const glm::vec3 position(positions[i]);
        glm::vec3 totalForce(0.f);
        for (int j = 0; j < n; j++) {
            if (i != j) {
                totalForce += gravity(glm::vec3(positions[j]) - position, masses[j].x, squaredSoftening);
            }
        }
        forces[i] = glm::vec4(totalForce, 0.f);
    }

    // Forces depend on every position, so they must all be ready before anything moves
    const float kickStep = nextKickStep();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        particles->updateParticlePosition(i, kickStep, timeStep);
    }
}
