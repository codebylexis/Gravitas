#ifndef N_BODY_PARTICLESYSTEMBALL_H
#define N_BODY_PARTICLESYSTEMBALL_H

#include <random>
#include "ParticleSystemInitializer.h"

// Solid ball, almost at rest, that collapses under its own gravity
class ParticleSystemBall : public ParticleSystemInitializer {
public:
    ParticleSystemBall(size_t numParticles, unsigned int seed);
    std::unique_ptr<ParticleSystem> generateParticles(glm::vec3 worldDimensions) override;

private:
    size_t totalParticles;
    std::mt19937 rng;
};

#endif //N_BODY_PARTICLESYSTEMBALL_H
