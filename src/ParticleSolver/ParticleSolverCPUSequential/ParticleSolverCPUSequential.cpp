// Brute-force solver on one CPU thread, using SIMD instructions. Every other solver is checked against this one.

#include "ParticleSolverCPUSequential.h"

ParticleSolverCPUSequential::ParticleSolverCPUSequential(float timeStep, float squaredSoftening)
    : ParticleSolver(timeStep, squaredSoftening) {}

void ParticleSolverCPUSequential::updateParticlePositions(ParticleSystem *particles) {
    const int n = static_cast<int>(particles->size());
    const auto &positions = particles->getPositions();
    auto &forces = particles->getForces();
    bodies.load(*particles);

    for (int i = 0; i < n; i++) {
        forces[i] = glm::vec4(gravity(bodies, glm::vec3(positions[i]), squaredSoftening), 0.f);
    }

    // Forces depend on every position, so they must all be ready before anything moves
    const float kickStep = nextKickStep();
    for (int i = 0; i < n; i++) {
        particles->updateParticlePosition(i, kickStep, timeStep);
    }
}
