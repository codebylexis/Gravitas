// Barnes-Hut solver running entirely on the GPU. Particle data stays in GPU buffers the
// whole time; the renderer draws straight from them.

#include "ParticleSolverBHutGPU.h"

ParticleSolverBHutGPU::ParticleSolverBHutGPU(float timeStep, float squaredSoftening, int n, float theta)
    : ParticleSolver(timeStep, squaredSoftening),
      theta(theta),
      octree(n),
      positionCalculator("ComputeShaders/updateParticles.glsl"),
      forceCalculator("ComputeShaders/forceCalculateBarnesHut.glsl") {}

void ParticleSolverBHutGPU::updateParticlePositions(ParticleSystem *particles) {
    const int n = static_cast<int>(particles->size());

    octree.computeBoundingBox();
    particles->gpuSort();
    octree.build();

    // One thread per particle walks the tree
    forceCalculator.use();
    forceCalculator.setInt("numParticles", n);
    forceCalculator.setFloat("squaredSoftening", squaredSoftening);
    forceCalculator.setFloat("squaredTheta", theta * theta);
    forceCalculator.setInt("fatherTreeNodes", octree.getFatherTreeNodes());
    forceCalculator.dispatch(n, 1024);

    positionCalculator.use();
    positionCalculator.setInt("numParticles", n);
    positionCalculator.setFloat("kickStep", nextKickStep());
    positionCalculator.setFloat("driftStep", timeStep);
    positionCalculator.dispatch(n, 64);
}
