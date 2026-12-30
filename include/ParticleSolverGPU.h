#ifndef N_BODY_PARTICLESOLVERGPU_H
#define N_BODY_PARTICLESOLVERGPU_H

#include <string>
#include "ComputeShader.h"
#include "ParticleSolver.h"

// Brute force, O(n^2), on the GPU. Runs either the plain or the tiled force shader;
// blockSize must match the local_size_x declared in that shader.
class ParticleSolverGPU : public ParticleSolver {
public:
    ParticleSolverGPU(float timeStep, float squaredSoftening, const std::string &forceShader, int blockSize);
    void updateParticlePositions(ParticleSystem *particles) override;
    bool usesGPU() const override { return true; }

private:
    ComputeShader positionCalculator, forceCalculator;
    int blockSize;
};

#endif //N_BODY_PARTICLESOLVERGPU_H
