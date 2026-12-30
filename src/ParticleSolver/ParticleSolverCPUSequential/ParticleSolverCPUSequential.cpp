// Brute-force solver on one CPU thread. Every other solver is checked against this one.

#include "ParticleSolverCPUSequential.h"
#include "Gravity.h"

ParticleSolverCPUSequential::ParticleSolverCPUSequential(float timeStep, float squaredSoftening)
    : ParticleSolver(timeStep, squaredSoftening) {}

void ParticleSolverCPUSequential::updateParticlePositions(ParticleSystem *particles) {
    const int n = static_cast<int>(particles->size());
    const auto &positions = particles->getPositions();
    const auto &masses = particles->getMasses();
    auto &forces = particles->getForces();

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
    for (int i = 0; i < n; i++) {
        particles->updateParticlePosition(i, kickStep, timeStep);
    }
}
