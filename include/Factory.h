#ifndef N_BODY_FACTORY_H
#define N_BODY_FACTORY_H

#include <memory>
#include <string>
#include "enums.h"
#include "ParticleSolver.h"
#include "ParticleSystemInitializer.h"

// Create the solver and the initializer selected on the command line.
// New solvers and initializers are registered here and in enums.h.

constexpr float DEFAULT_THETA = 0.5f;

bool needsComputeShaders(Version version);

// theta is the opening angle of the Barnes-Hut solvers. The GPU versions require a current
// OpenGL 4.3 context.
std::unique_ptr<ParticleSolver> createSolver(
    Version version, float timeStep, float squaredSoftening, int numParticles, float theta = DEFAULT_THETA);

// filePath is only used by SYSTEM_FILE; seed makes the random initializers repeatable
std::unique_ptr<ParticleSystemInitializer> createInitializer(
    InitializationType type, size_t numParticles, unsigned int seed, const std::string &filePath = "");

#endif //N_BODY_FACTORY_H
