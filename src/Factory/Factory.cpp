#include "Factory.h"
#include <stdexcept>

#include "ParticleSolverBHutCPUParallel.h"
#include "ParticleSolverBHutCPUSeq.h"
#include "ParticleSolverBHutGPU.h"
#include "ParticleSolverCPUParallel.h"
#include "ParticleSolverCPUSequential.h"
#include "ParticleSolverFastMultipole.h"
#include "ParticleSolverGPU.h"

#include "ParticleSystemBall.h"
#include "ParticleSystemCollision.h"
#include "ParticleSystemCubeInitializer.h"
#include "ParticleSystemCubeSurface.h"
#include "ParticleSystemFile.h"
#include "ParticleSystemGalaxyInitializer.h"
#include "ParticleSystemLagrange.h"
#include "ParticleSystemSphere.h"

bool needsComputeShaders(Version version) {
    return version == PP_GPU_PARALLEL || version == PP_GPU_OPTIMIZED || version == BARNES_HUT_GPU_PARALLEL;
}

float defaultTheta(Version version) {
    return version == FAST_MULTIPOLE_CPU ? 0.4f : 0.5f;
}

std::unique_ptr<ParticleSolver> createSolver(Version version, float dt, float softening, int n, std::optional<float> chosenTheta) {
    const float theta = chosenTheta.value_or(defaultTheta(version));
    switch (version) {
        case PP_CPU_SEQUENTIAL:
            return std::make_unique<ParticleSolverCPUSequential>(dt, softening);
        case PP_CPU_PARALLEL:
            return std::make_unique<ParticleSolverCPUParallel>(dt, softening);
        case PP_GPU_PARALLEL:
            return std::make_unique<ParticleSolverGPU>(dt, softening, "ComputeShaders/forceCalculation.glsl", 64);
        case PP_GPU_OPTIMIZED:
            return std::make_unique<ParticleSolverGPU>(dt, softening, "ComputeShaders/forceCalculationOptimized.glsl", 320);
        case BARNES_HUT_CPU_SEQ:
            return std::make_unique<ParticleSolverBHutCPUSeq>(dt, softening, theta);
        case BARNES_HUT_CPU_PARALLEL:
            return std::make_unique<ParticleSolverBHutCPUParallel>(dt, softening, theta);
        case BARNES_HUT_GPU_PARALLEL:
            return std::make_unique<ParticleSolverBHutGPU>(dt, softening, n, theta);
        case FAST_MULTIPOLE_CPU:
            return std::make_unique<ParticleSolverFastMultipole>(dt, softening, theta);
    }
    throw std::invalid_argument("Unknown solver version");
}

std::unique_ptr<ParticleSystemInitializer> createInitializer(
    InitializationType type, size_t n, unsigned int seed, const std::string &filePath)
{
    switch (type) {
        case CUBE:
            return std::make_unique<ParticleSystemCubeInitializer>(n, seed);
        case GALAXY:
            return std::make_unique<ParticleSystemGalaxyInitializer>(n, seed);
        case COLLISION:
            return std::make_unique<ParticleSystemCollision>(n, seed);
        case LAGRANGE:
            return std::make_unique<ParticleSystemLagrange>();
        case SPHERE:
            return std::make_unique<ParticleSystemSphere>(n, seed);
        case BALL:
            return std::make_unique<ParticleSystemBall>(n, seed);
        case CUBE_SURFACE:
            return std::make_unique<ParticleSystemCubeSurface>(n, seed);
        case SYSTEM_FILE:
            return std::make_unique<ParticleSystemFile>(filePath);
    }
    throw std::invalid_argument("Unknown initialization type");
}
