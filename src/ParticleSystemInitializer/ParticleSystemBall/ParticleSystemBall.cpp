#include "ParticleSystemBall.h"

ParticleSystemBall::ParticleSystemBall(size_t numParticles, unsigned int seed) : totalParticles(numParticles), rng(seed) {}

std::unique_ptr<ParticleSystem> ParticleSystemBall::generateParticles(glm::vec3 worldDimensions) {
    std::vector<Particle> particles;
    particles.reserve(totalParticles);

    const glm::vec3 center = worldDimensions * 0.5f;
    const float radius = glm::length(worldDimensions) / 3.f;
    const float averageMass = worldDimensions.x * worldDimensions.y * worldDimensions.z / totalParticles;

    // Very low initial velocities, so gravity dominates and the ball collapses
    const float maxVelocity = glm::length(worldDimensions) * 0.001f;
    std::uniform_real_distribution<float> symmetric(-1.f, 1.f);
    std::uniform_real_distribution<float> unit(0.f, 1.f);
    const auto randomVector = [&] { return glm::vec3(symmetric(rng), symmetric(rng), symmetric(rng)); };

    for (size_t i = 0; i < totalParticles; i++) {
        // Rejection sampling gives a uniform density inside the ball
        glm::vec3 offset;
        do {
            offset = randomVector();
        } while (glm::dot(offset, offset) > 1.f);

        // Small displacements create the density fluctuations that gravity amplifies
        const glm::vec3 position = center + (offset + randomVector() * 0.05f) * radius;

        // Squaring the random number makes light particles more common than heavy ones
        const float u = unit(rng);
        const float mass = averageMass * (0.5f + 4.5f * u * u);

        particles.push_back({position, randomVector() * maxVelocity, mass});
    }

    return std::make_unique<ParticleSystem>(particles);
}
