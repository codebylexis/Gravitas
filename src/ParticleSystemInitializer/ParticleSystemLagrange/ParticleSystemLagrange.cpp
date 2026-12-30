#include "ParticleSystemLagrange.h"
#include <cmath>
#include "Gravity.h"

std::unique_ptr<ParticleSystem> ParticleSystemLagrange::generateParticles(glm::vec3 worldDimensions) {
    constexpr int bodies = 3;
    constexpr float mass = 10.5f;
    const glm::vec3 center = worldDimensions * 0.5f;
    const float side = glm::length(worldDimensions) / 10.f;
    const float radius = side / std::sqrt(3.f);  // distance from the center to each vertex

    // Slightly faster than a circular orbit, whose speed is sqrt(G * mass / side),
    // so the triangle keeps its shape while it grows and shrinks
    const float speed = 0.5f * std::sqrt(G * mass * bodies / radius);

    std::vector<Particle> particles;
    for (int i = 0; i < bodies; i++) {
        const float angle = glm::radians(90.f + 120.f * i);
        const glm::vec3 direction(std::cos(angle), std::sin(angle), 0.f);
        const glm::vec3 tangent(direction.y, -direction.x, 0.f);
        particles.push_back({center + direction * radius, tangent * speed, mass});
    }

    return std::make_unique<ParticleSystem>(particles);
}
