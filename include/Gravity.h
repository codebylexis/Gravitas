#ifndef N_BODY_GRAVITY_H
#define N_BODY_GRAVITY_H

#include <cmath>
#include <glm/glm.hpp>

// Gravitational constant, in simulation units
constexpr float G = 1.0f;

// Acceleration caused by a body of the given mass at `offset` from the particle.
// Plummer softening replaces r^3 with (r^2 + eps^2)^(3/2), which keeps the result
// finite when two particles get arbitrarily close.
inline glm::vec3 gravity(const glm::vec3 &offset, float mass, float squaredSoftening) {
    const float softened = glm::dot(offset, offset) + squaredSoftening;
    return offset * (G * mass / (softened * std::sqrt(softened)));
}

#endif //N_BODY_GRAVITY_H
