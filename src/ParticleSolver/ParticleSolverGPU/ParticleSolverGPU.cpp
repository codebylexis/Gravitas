// Brute-force solver on the GPU. One dispatch computes the forces, a second integrates.

#include "ParticleSolverGPU.h"

ParticleSolverGPU::ParticleSolverGPU(float timeStep, float squaredSoftening, const std::string &forceShader, int blockSize)
    : ParticleSolver(timeStep, squaredSoftening),
      positionCalculator("ComputeShaders/updateParticles.glsl"),
      forceCalculator(forceShader),
      blockSize(blockSize) {}

void ParticleSolverGPU::updateParticlePositions(ParticleSystem *particles) {
    const int n = static_cast<int>(particles->size());

    forceCalculator.use();
    forceCalculator.setInt("numParticles", n);
    forceCalculator.setFloat("squaredSoftening", squaredSoftening);
    forceCalculator.dispatch(n, blockSize);

    positionCalculator.use();
    positionCalculator.setInt("numParticles", n);
    positionCalculator.setFloat("kickStep", nextKickStep());
    positionCalculator.setFloat("driftStep", timeStep);
    positionCalculator.dispatch(n, 64);
}
