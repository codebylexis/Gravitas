#include "ParticleSystemGalaxyInitializer.h"
#include <algorithm>
#include <cmath>
#include <glm/gtc/constants.hpp>

namespace {
    using Real = std::uniform_real_distribution<float>;

    std::vector<Particle> generateWideDisk(size_t count, glm::vec3 world, float averageMass, std::mt19937 &rng) {
        const float bulgeRadius = world.x / 10.f;
        const float innerRadius = world.x / 2.f;
        const float speed = glm::length(world) / 4.f;
        Real randomRadius(0.f, world.x);
        Real randomAngle(0.f, glm::two_pi<float>());
        Real randomHeight(0.1f, world.z / 5.f);

        std::vector<Particle> particles;
        particles.reserve(count);
        for (size_t i = 0; i < count; i++) {
            const float radius = randomRadius(rng);
            const float angle = randomAngle(rng);
            const glm::vec3 radial(std::cos(angle), std::sin(angle), 0.f);
            const glm::vec3 tangent(-radial.y, radial.x, 0.f);
            const glm::vec3 height(0.f, 0.f, randomHeight(rng));

            // Every particle rotates at the same speed. The inner half also falls inwards,
            // faster the farther out it starts, which compresses it into a dense core.
            glm::vec3 velocity = tangent * speed;
            if (radius < innerRadius) {
                velocity -= radial * (speed * radius / innerRadius);
            }

            const float mass = averageMass * (radius < bulgeRadius ? 0.7f : 0.5f);
            particles.push_back({world * 0.5f + radial * radius + height, velocity, mass});
        }
        return particles;
    }

    std::vector<Particle> generateSpiralDisk(size_t count, glm::vec3 world, float averageMass, std::mt19937 &rng) {
        // Shape of this particular galaxy
        const float bulgeRadius = world.x * Real(0.05f, 0.15f)(rng);
        const float diskRadius = world.x * Real(0.3f, 0.5f)(rng);
        const float thickness = diskRadius * Real(0.02f, 0.10f)(rng);
        const int arms = std::uniform_int_distribution<int>(2, 6)(rng);
        const float armTightness = Real(0.5f, 2.f)(rng);

        // 70% of the galaxies are calm; the rest are faster and more turbulent
        const bool calm = std::bernoulli_distribution(0.7)(rng);
        const float baseSpeed = diskRadius * 0.5f * (calm ? Real(0.5f, 0.9f) : Real(0.8f, 1.5f))(rng);
        Real randomArmStrength = calm ? Real(0.05f, 0.2f) : Real(0.1f, 0.5f);
        std::normal_distribution<float> dispersion(0.f, baseSpeed * (calm ? 0.05f : 0.15f));

        Real unit(0.f, 1.f);
        Real randomAngle(0.f, glm::two_pi<float>());
        Real randomMassFactor(0.8f, 1.2f);
        std::normal_distribution<float> randomHeight(0.f, thickness / 3.f);

        std::vector<Particle> particles;
        particles.reserve(count);
        for (size_t i = 0; i < count; i++) {
            // The square root spreads the particles evenly over the area of the disk
            const float radius = diskRadius * std::sqrt(unit(rng));
            const float angle = randomAngle(rng);
            const glm::vec3 radial(std::cos(angle), std::sin(angle), 0.f);
            const glm::vec3 tangent(-radial.y, radial.x, 0.f);
            const glm::vec3 height(0.f, 0.f, randomHeight(rng));

            // The rotation speed grows inside the bulge and is constant outside
            const float speed = baseSpeed * std::min(radius / bulgeRadius, 1.5f);

            // Radial velocity waves along logarithmic spirals form the arms
            const float spiralPhase = armTightness * std::log(std::max(radius / bulgeRadius, 1.f));
            const float armSpeed = randomArmStrength(rng) * speed * std::cos(arms * (angle - spiralPhase));

            const glm::vec3 noise(dispersion(rng), dispersion(rng), dispersion(rng) * 0.5f);
            const float mass = averageMass * randomMassFactor(rng) * (radius < bulgeRadius ? 1.5f : 1.f);
            particles.push_back({
                world * 0.5f + radial * radius + height,
                tangent * speed + radial * armSpeed + noise,
                mass
            });
        }
        return particles;
    }
}

ParticleSystemGalaxyInitializer::ParticleSystemGalaxyInitializer(size_t numParticles, unsigned int seed)
    : totalParticles(numParticles), rng(seed) {}

std::unique_ptr<ParticleSystem> ParticleSystemGalaxyInitializer::generateParticles(glm::vec3 worldDimensions) {
    const float averageMass = worldDimensions.x * worldDimensions.y * worldDimensions.z / totalParticles;
    const auto generate = std::bernoulli_distribution(0.5)(rng) ? generateWideDisk : generateSpiralDisk;
    return std::make_unique<ParticleSystem>(generate(totalParticles, worldDimensions, averageMass, rng));
}
