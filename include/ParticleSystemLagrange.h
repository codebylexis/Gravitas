#ifndef N_BODY_PARTICLESYSTEMLAGRANGE_H
#define N_BODY_PARTICLESYSTEMLAGRANGE_H

#include "ParticleSystemInitializer.h"

// Three equal masses on an equilateral triangle, orbiting their common center
class ParticleSystemLagrange : public ParticleSystemInitializer {
public:
    std::unique_ptr<ParticleSystem> generateParticles(glm::vec3 worldDimensions) override;
};

#endif //N_BODY_PARTICLESYSTEMLAGRANGE_H
