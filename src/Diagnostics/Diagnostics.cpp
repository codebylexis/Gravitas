#include "Diagnostics.h"
#include <cmath>
#include "Gravity.h"

Energy measureEnergy(const ParticleSystem &particles, float squaredSoftening, float kick) {
    const int n = static_cast<int>(particles.size());
    const auto &positions = particles.getPositions();
    const auto &masses = particles.getMasses();
    double kinetic = 0.0, potential = 0.0, virial = 0.0;

    #pragma omp parallel for reduction(+: kinetic, potential, virial)
    for (int i = 0; i < n; i++) {
        const glm::dvec3 position(positions[i]);
        double ax = 0.0, ay = 0.0, az = 0.0, sum = 0.0;
        #pragma omp simd reduction(+: ax, ay, az, sum)
        for (int j = 0; j < n; j++) {
            const double dx = positions[j].x - position.x, dy = positions[j].y - position.y, dz = positions[j].z - position.z;
            const double inverse2 = 1.0 / (dx * dx + dy * dy + dz * dz + squaredSoftening);
            const double inverse = std::sqrt(inverse2), mass = masses[j].x;
            sum += mass * inverse;
            ax += dx * mass * inverse * inverse2;
            ay += dy * mass * inverse * inverse2;
            az += dz * mass * inverse * inverse2;
        }
        const double mass = masses[i].x;
        const glm::dvec3 acceleration = glm::dvec3(ax, ay, az) * static_cast<double>(G);
        const glm::dvec3 velocity = glm::dvec3(particles.getVelocities()[i]) + acceleration * static_cast<double>(kick);
        kinetic += 0.5 * mass * glm::dot(velocity, velocity);
        // The sum includes the particle itself, which is not an interaction
        potential -= 0.5 * G * mass * (sum - mass / std::sqrt(static_cast<double>(squaredSoftening)));
        virial += mass * glm::dot(position, acceleration);
    }
    return {kinetic, potential, virial};
}
