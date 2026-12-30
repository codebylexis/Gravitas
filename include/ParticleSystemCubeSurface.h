#ifndef PARTICLESYSTEMCUBESURFACE_H
#define PARTICLESYSTEMCUBESURFACE_H

#include <random>
#include "ParticleSystemInitializer.h"

// Particles spread over the six faces of a cube, with small random velocities
class ParticleSystemCubeSurface : public ParticleSystemInitializer {
public:
    ParticleSystemCubeSurface(size_t numParticles, unsigned int seed);
    std::unique_ptr<ParticleSystem> generateParticles(glm::vec3 worldDimensions) override;

private:
    size_t totalParticles;
    std::mt19937 rng;
};

#endif //PARTICLESYSTEMCUBESURFACE_H
