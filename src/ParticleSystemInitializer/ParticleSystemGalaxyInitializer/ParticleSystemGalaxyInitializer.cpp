#include "ParticleSystemGalaxyInitializer.h"
#include "Galaxy.h"

ParticleSystemGalaxyInitializer::ParticleSystemGalaxyInitializer(size_t numParticles, unsigned int seed)
    : totalParticles(numParticles), rng(seed) {}

std::unique_ptr<ParticleSystem> ParticleSystemGalaxyInitializer::generateParticles(glm::vec3 worldDimensions) {
    const float mass = worldDimensions.x * worldDimensions.y * worldDimensions.z;
    std::vector<Particle> particles = createGalaxy(totalParticles, mass, rng);
    for (Particle &p : particles) {
        p.position += worldDimensions * 0.5f;
    }
    return std::make_unique<ParticleSystem>(particles);
}
