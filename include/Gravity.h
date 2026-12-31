#ifndef N_BODY_GRAVITY_H
#define N_BODY_GRAVITY_H

#include <cmath>
#include <vector>
#include <glm/glm.hpp>
#include "ParticleSystem.h"

// Gravitational constant, in simulation units
constexpr float G = 1.0f;

// Bodies that attract, with one array per coordinate so that SIMD instructions can load
// several bodies at once
struct Bodies {
    std::vector<float> x, y, z, mass;

    size_t size() const { return x.size(); }

    void clear() {
        for (auto *v : {&x, &y, &z, &mass}) v->clear();
    }

    void append(const Bodies &other, size_t begin, size_t end) {
        x.insert(x.end(), other.x.begin() + begin, other.x.begin() + end);
        y.insert(y.end(), other.y.begin() + begin, other.y.begin() + end);
        z.insert(z.end(), other.z.begin() + begin, other.z.begin() + end);
        mass.insert(mass.end(), other.mass.begin() + begin, other.mass.begin() + end);
    }

    void append(const glm::vec3 &position, float bodyMass) {
        x.push_back(position.x);
        y.push_back(position.y);
        z.push_back(position.z);
        mass.push_back(bodyMass);
    }

    void load(const ParticleSystem &particles) {
        const size_t n = particles.size();
        for (auto *v : {&x, &y, &z, &mass}) v->resize(n);
        for (size_t i = 0; i < n; i++) {
            const glm::vec4 &p = particles.getPositions()[i];
            x[i] = p.x;
            y[i] = p.y;
            z[i] = p.z;
            mass[i] = particles.getMasses()[i].x;
        }
    }
};

// Acceleration at `position` caused by all the bodies.
// Plummer softening replaces r^3 with (r^2 + eps^2)^(3/2), which keeps the result finite
// when two particles get arbitrarily close. It also makes the pull of a particle on itself
// exactly zero, so the loop needs no branch and the compiler can vectorize it.
inline glm::vec3 gravity(const Bodies &bodies, const glm::vec3 &position, float squaredSoftening) {
    const float *x = bodies.x.data(), *y = bodies.y.data(), *z = bodies.z.data(), *mass = bodies.mass.data();
    const int count = static_cast<int>(bodies.size());
    const float px = position.x, py = position.y, pz = position.z;
    float ax = 0.f, ay = 0.f, az = 0.f;

    #pragma omp simd reduction(+: ax, ay, az)
    for (int j = 0; j < count; j++) {
        const float dx = x[j] - px, dy = y[j] - py, dz = z[j] - pz;
        const float softened = dx * dx + dy * dy + dz * dz + squaredSoftening;
        const float scale = G * mass[j] / (softened * std::sqrt(softened));
        ax += dx * scale;
        ay += dy * scale;
        az += dz * scale;
    }
    return {ax, ay, az};
}

#endif //N_BODY_GRAVITY_H
