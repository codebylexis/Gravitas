#include "ParticleSystemCubeSurface.h"

ParticleSystemCubeSurface::ParticleSystemCubeSurface(size_t numParticles, unsigned int seed) : totalParticles(numParticles), rng(seed) {}

std::unique_ptr<ParticleSystem> ParticleSystemCubeSurface::generateParticles(glm::vec3 worldDimensions) {
    std::vector<Particle> particles;
    particles.reserve(totalParticles);

    const float maxVelocity = glm::length(worldDimensions) / 20.f;
    const float averageMass = worldDimensions.x * worldDimensions.y * worldDimensions.z / totalParticles * 1.2f;
    std::uniform_real_distribution<float> unit(0.f, 1.f);
    std::uniform_int_distribution<int> face(0, 5);
    std::uniform_real_distribution<float> velocity(-maxVelocity, maxVelocity);
    std::uniform_real_distribution<float> massFactor(0.8f, 1.3f);

    for (size_t i = 0; i < totalParticles; i++) {
        // Pick a point in the cube, then flatten one axis onto one of its two faces
        glm::vec3 position(unit(rng), unit(rng), unit(rng));
        const int side = face(rng);
        position[side / 2] = static_cast<float>(side % 2);

        const glm::vec3 initialVelocity(velocity(rng), velocity(rng), velocity(rng));
        particles.push_back({position * worldDimensions, initialVelocity, averageMass * massFactor(rng)});
    }

    return std::make_unique<ParticleSystem>(particles);
}
