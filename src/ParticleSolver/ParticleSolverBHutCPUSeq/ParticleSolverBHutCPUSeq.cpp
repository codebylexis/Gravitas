// Sequential Barnes-Hut solver: build the octree, walk it once per particle, integrate.

#include "ParticleSolverBHutCPUSeq.h"

ParticleSolverBHutCPUSeq::ParticleSolverBHutCPUSeq(float timeStep, float squaredSoftening, int n)
    : ParticleSolver(timeStep, squaredSoftening), octree(n) {}

void ParticleSolverBHutCPUSeq::updateParticlePositions(ParticleSystem *particles) {
    const int n = static_cast<int>(particles->size());

    octree.build(*particles);

    for (int i = 0; i < n; i++) {
        const glm::vec3 position(particles->getPositions()[i]);
        particles->getForces()[i] = glm::vec4(octree.computeGravityForce(position, squaredSoftening), 0.f);
    }

    const float kickStep = nextKickStep();
    for (int i = 0; i < n; i++) {
        particles->updateParticlePosition(i, kickStep, timeStep);
    }
}
