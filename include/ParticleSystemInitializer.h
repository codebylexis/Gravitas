#ifndef PARTICLESYSTEMINITIALIZER_H
#define PARTICLESYSTEMINITIALIZER_H

#include <memory>
#include "ParticleSystem.h"

// Generates the initial particles. The world spans from the origin to worldDimensions.
class ParticleSystemInitializer {
public:
    virtual ~ParticleSystemInitializer() = default;
    virtual std::unique_ptr<ParticleSystem> generateParticles(glm::vec3 worldDimensions) = 0;
};

#endif //PARTICLESYSTEMINITIALIZER_H
