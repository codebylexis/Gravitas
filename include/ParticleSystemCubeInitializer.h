#ifndef PARTICLESYSTEMCUBEINITIALIZER_H
#define PARTICLESYSTEMCUBEINITIALIZER_H

#include <random>
#include "ParticleSystemInitializer.h"

// Particles spread uniformly through a cube, with small random velocities
class ParticleSystemCubeInitializer : public ParticleSystemInitializer {
public:
    ParticleSystemCubeInitializer(size_t numParticles, unsigned int seed);
    std::unique_ptr<ParticleSystem> generateParticles(glm::vec3 worldDimensions) override;

private:
    size_t totalParticles;
    std::mt19937 rng;
};

#endif //PARTICLESYSTEMCUBEINITIALIZER_H
