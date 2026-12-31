#include "ParticleSystemCollision.h"
#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include "Galaxy.h"
#include "Gravity.h"

namespace {
    constexpr float SEPARATION = 6.f;    // initial distance between the centers
    constexpr float PERICENTER = 0.9f;   // closest approach, if they were two point masses
}

ParticleSystemCollision::ParticleSystemCollision(size_t numParticles, unsigned int seed)
    : totalParticles(numParticles), rng(seed) {}

std::unique_ptr<ParticleSystem> ParticleSystemCollision::generateParticles(glm::vec3 worldDimensions) {
    const float mass = worldDimensions.x * worldDimensions.y * worldDimensions.z;

    // Parabolic orbit: the galaxies fall from rest at infinity. Its energy is zero, and its
    // angular momentum follows from the closest approach.
    const float squaredSpeed = 2.f * G * mass / SEPARATION;
    const float sideways = std::sqrt(2.f * G * mass * PERICENTER) / SEPARATION;
    const float inwards = std::sqrt(squaredSpeed - sideways * sideways);

    // The first disk lies close to the orbital plane and turns the same way as the orbit, which
    // draws out long tidal tails. The second one is steeply tilted.
    std::uniform_real_distribution<float> variation(-15.f, 15.f);
    const float tilts[2] = {15.f + variation(rng), 65.f + variation(rng)};

    std::vector<Particle> particles;
    particles.reserve(totalParticles);
    for (int g = 0; g < 2; g++) {
        const float side = g == 0 ? -0.5f : 0.5f;
        const glm::vec3 center = worldDimensions * 0.5f + glm::vec3(side * SEPARATION, 0.f, 0.f);
        const glm::vec3 drift(-side * inwards, side * sideways, 0.f);
        const glm::mat3 tilt(glm::rotate(glm::mat4(1.f), glm::radians(tilts[g]), glm::vec3(0.6f, 0.8f, 0.f)));

        const size_t count = g == 0 ? totalParticles - totalParticles / 2 : totalParticles / 2;
        for (Particle p : createGalaxy(count, mass * 0.5f, rng)) {
            p.position = center + tilt * p.position;
            p.velocity = drift + tilt * p.velocity;
            if (g == 1 && p.kind == ParticleKind::Star) p.kind = ParticleKind::CompanionStar;
            particles.push_back(p);
        }
    }
    return std::make_unique<ParticleSystem>(particles);
}
