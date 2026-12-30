#ifndef N_BODY_PARTICLESYSTEMSPHERE_H
#define N_BODY_PARTICLESYSTEMSPHERE_H

#include <random>
#include "ParticleSystemInitializer.h"

// Hollow sphere that expands, collapses or spins; the seed decides which
class ParticleSystemSphere : public ParticleSystemInitializer {
public:
    ParticleSystemSphere(size_t numParticles, unsigned int seed);
    std::unique_ptr<ParticleSystem> generateParticles(glm::vec3 worldDimensions) override;

private:
    size_t totalParticles;
    std::mt19937 rng;
};

#endif //N_BODY_PARTICLESYSTEMSPHERE_H
