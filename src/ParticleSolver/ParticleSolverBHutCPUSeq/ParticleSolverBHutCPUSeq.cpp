// Sequential Barnes-Hut solver: build the octree, compute the forces with it, integrate.

#include "ParticleSolverBHutCPUSeq.h"

ParticleSolverBHutCPUSeq::ParticleSolverBHutCPUSeq(float timeStep, float squaredSoftening, float theta)
    : ParticleSolver(timeStep, squaredSoftening), octree(theta, 1) {}

void ParticleSolverBHutCPUSeq::updateParticlePositions(ParticleSystem *particles) {
    octree.build(*particles);
    octree.computeForces(*particles, squaredSoftening);

    const float kickStep = nextKickStep();
    for (size_t i = 0; i < particles->size(); i++) {
        particles->updateParticlePosition(i, kickStep, timeStep);
    }
}
