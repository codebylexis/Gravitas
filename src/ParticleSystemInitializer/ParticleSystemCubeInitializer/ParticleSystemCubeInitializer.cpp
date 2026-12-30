#include "ParticleSystemCubeInitializer.h"

ParticleSystemCubeInitializer::ParticleSystemCubeInitializer(size_t numParticles, unsigned int seed) : totalParticles(numParticles), rng(seed) {}

std::unique_ptr<ParticleSystem> ParticleSystemCubeInitializer::generateParticles(glm::vec3 worldDimensions) {
    std::vector<Particle> particles;
    particles.reserve(totalParticles);

    const float maxVelocity = glm::length(worldDimensions) / 20.f;
    const float averageMass = worldDimensions.x * worldDimensions.y * worldDimensions.z / totalParticles * 1.2f;
    std::uniform_real_distribution<float> unit(0.f, 1.f);
    std::uniform_real_distribution<float> velocity(-maxVelocity, maxVelocity);
    std::uniform_real_distribution<float> massFactor(0.8f, 1.3f);

    for (size_t i = 0; i < totalParticles; i++) {
        const glm::vec3 position = glm::vec3(unit(rng), unit(rng), unit(rng)) * worldDimensions;
        const glm::vec3 initialVelocity(velocity(rng), velocity(rng), velocity(rng));
        particles.push_back({position, initialVelocity, averageMass * massFactor(rng)});
    }

    return std::make_unique<ParticleSystem>(particles);
}
