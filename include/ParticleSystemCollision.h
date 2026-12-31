#ifndef N_BODY_PARTICLESYSTEMCOLLISION_H
#define N_BODY_PARTICLESYSTEMCOLLISION_H

#include <random>
#include "ParticleSystemInitializer.h"

// Two disk galaxies that fall towards each other. The seed sets their tilt.
class ParticleSystemCollision : public ParticleSystemInitializer {
public:
    ParticleSystemCollision(size_t numParticles, unsigned int seed);
    std::unique_ptr<ParticleSystem> generateParticles(glm::vec3 worldDimensions) override;

private:
    size_t totalParticles;
    std::mt19937 rng;
};

#endif //N_BODY_PARTICLESYSTEMCOLLISION_H
