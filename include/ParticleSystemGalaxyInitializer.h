#ifndef N_BODY_PARTICLESYSTEMGALAXYINITIALIZER_H
#define N_BODY_PARTICLESYSTEMGALAXYINITIALIZER_H

#include <random>
#include "ParticleSystemInitializer.h"

// One stable disk galaxy in the middle of the world. See Galaxy.h.
class ParticleSystemGalaxyInitializer : public ParticleSystemInitializer {
public:
    ParticleSystemGalaxyInitializer(size_t numParticles, unsigned int seed);
    std::unique_ptr<ParticleSystem> generateParticles(glm::vec3 worldDimensions) override;

private:
    size_t totalParticles;
    std::mt19937 rng;
};

#endif //N_BODY_PARTICLESYSTEMGALAXYINITIALIZER_H
