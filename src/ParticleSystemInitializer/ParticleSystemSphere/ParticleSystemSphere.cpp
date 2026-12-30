#include "ParticleSystemSphere.h"

ParticleSystemSphere::ParticleSystemSphere(size_t numParticles, unsigned int seed) : totalParticles(numParticles), rng(seed) {}

std::unique_ptr<ParticleSystem> ParticleSystemSphere::generateParticles(glm::vec3 worldDimensions) {
    std::vector<Particle> particles;
    particles.reserve(totalParticles);

    enum Pattern { EXPANDING, COLLAPSING, SPINNING };
    const int pattern = std::uniform_int_distribution<int>(EXPANDING, SPINNING)(rng);

    const glm::vec3 center = worldDimensions * 0.5f;
    const float radius = glm::length(worldDimensions) / 3.f;
    const glm::vec3 spinAxis = glm::normalize(glm::vec3(0.2f, 1.f, -0.1f));
    const float averageMass = worldDimensions.x * worldDimensions.y * worldDimensions.z / totalParticles * 0.5f;
    const float averageSpeed = glm::length(worldDimensions) / 15.f;
    std::uniform_real_distribution<float> massFactor(0.7f, 1.3f);
    std::uniform_real_distribution<float> speedFactor(0.5f, 1.5f);
    std::normal_distribution<float> normal(0.f, 1.f);

    for (size_t i = 0; i < totalParticles; i++) {
        // Normalizing a normally distributed vector gives a uniform direction. Vectors that
        // are (almost) zero or parallel to the spin axis have no usable direction.
        glm::vec3 direction, tangent;
        do {
            direction = glm::vec3(normal(rng), normal(rng), normal(rng));
            tangent = glm::cross(spinAxis, direction);
        } while (glm::length(tangent) < 1e-6f);
        direction = glm::normalize(direction);

        glm::vec3 velocity = direction;
        if (pattern == COLLAPSING) velocity = -direction;
        if (pattern == SPINNING) velocity = glm::normalize(tangent);

        particles.push_back({
            center + direction * radius,
            velocity * averageSpeed * speedFactor(rng),
            averageMass * massFactor(rng)
        });
    }

    return std::make_unique<ParticleSystem>(particles);
}
