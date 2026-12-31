// Disk galaxy in equilibrium, following the approach of Hernquist (1993), "N-body realizations
// of compound galaxies". Positions are drawn from the density of each component, and
// velocities are chosen so that random motions and rotation balance gravity:
//
//   * Halo and bulge: the isotropic Jeans equation gives the velocity dispersion that
//     supports a sphere against the gravity of the whole galaxy.
//   * Disk: stars follow nearly circular orbits. Their dispersion comes from the Toomre
//     stability criterion, and they rotate slightly slower than the circular speed to
//     compensate for it (asymmetric drift).

#include "Galaxy.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <glm/gtc/constants.hpp>
#include "Gravity.h"

namespace {
    // Lengths. The disk is visible up to about DISK_EDGE.
    constexpr float DISK_SCALE = 0.5f, DISK_HEIGHT = 0.1f, DISK_EDGE = 2.5f;
    constexpr float BULGE_SCALE = 0.1f, BULGE_EDGE = 1.5f;
    constexpr float HALO_SCALE = 2.f, HALO_EDGE = 10.f;

    // Fractions of the total mass and of the particles
    constexpr float DISK_MASS = 0.15f, BULGE_MASS = 0.03f, HALO_MASS = 1.f - DISK_MASS - BULGE_MASS;
    constexpr float BULGE_PARTICLES = 0.05f, HALO_PARTICLES = 0.5f;

    // Above 1 the disk does not fragment under its own gravity. At this value it still
    // responds with spiral arms.
    constexpr float TOOMRE_Q = 1.5f;

    // Function of the radius, sampled at logarithmic intervals
    class Table {
    public:
        static constexpr int SIZE = 512;
        static constexpr float FIRST = 1e-3f;

        static float radius(int i) { return FIRST * std::pow(HALO_EDGE / FIRST, static_cast<float>(i) / (SIZE - 1)); }

        float &operator[](int i) { return values[i]; }
        float operator[](int i) const { return values[i]; }

        float at(float r) const {
            const float position = std::log(std::max(r, FIRST) / FIRST) / std::log(HALO_EDGE / FIRST) * (SIZE - 1);
            const int i = std::min(static_cast<int>(position), SIZE - 2);
            return glm::mix(values[i], values[i + 1], std::min(position - static_cast<float>(i), 1.f));
        }

    private:
        std::vector<float> values = std::vector<float>(SIZE);
    };

    // Hernquist (1990) sphere, cut off at `edge`
    struct Sphere {
        float mass, scale, edge;

        static float square(float v) { return v * v; }
        float fractionAtEdge() const { return square(edge / (edge + scale)); }
        float massInside(float r) const {
            return r >= edge ? mass : mass * square(r / (r + scale)) / fractionAtEdge();
        }
        // Up to a constant factor, which cancels out in the Jeans equation
        float density(float r) const { return r >= edge ? 0.f : 1.f / (r * square(r + scale) * (r + scale)); }
        float randomRadius(float uniform) const {
            const float root = std::sqrt(uniform * fractionAtEdge());
            return scale * root / (1.f - root);
        }
    };

    struct Model {
        Sphere halo, bulge;
        float diskMass;
        Table gravityAt;     // inward acceleration, with the disk's mass spread over spheres
        Table escapeSpeed;
        Table circularSpeed; // in the plane of the disk
        Table epicyclic;     // frequency of small radial oscillations, kappa
    };

    float surfaceDensity(const Model &model, float r) {
        return model.diskMass / (glm::two_pi<float>() * DISK_SCALE * DISK_SCALE) * std::exp(-r / DISK_SCALE);
    }

    // Inward acceleration of the disk in its own plane, summed over rings. A disk pulls
    // harder in its plane than the same mass spread over spheres.
    float diskGravity(const Model &model, float r) {
        constexpr int rings = 200, sectors = 96;
        const float softening = GALAXY_SQUARED_SOFTENING + DISK_HEIGHT * DISK_HEIGHT;
        const float step = DISK_EDGE / rings;
        float sum = 0.f;
        for (int i = 0; i < rings; i++) {
            const float ring = (static_cast<float>(i) + 0.5f) * step;
            float ringSum = 0.f;
            for (int j = 0; j < sectors; j++) {
                const float x = r - ring * std::cos((static_cast<float>(j) + 0.5f) * glm::pi<float>() / sectors);
                const float squared = r * r + ring * ring - 2.f * r * (r - x) + softening;
                ringSum += x / (squared * std::sqrt(squared));
            }
            sum += surfaceDensity(model, ring) * ring * ringSum;
        }
        return G * sum * step * glm::two_pi<float>() / sectors;
    }

    Model createModel(float mass) {
        Model model{{mass * HALO_MASS, HALO_SCALE, HALO_EDGE}, {mass * BULGE_MASS, BULGE_SCALE, BULGE_EDGE},
                    mass * DISK_MASS, {}, {}, {}, {}};

        const auto softened = [](float enclosed, float r) {
            return G * enclosed * r / std::pow(r * r + GALAXY_SQUARED_SOFTENING, 1.5f);
        };
        for (int i = 0; i < Table::SIZE; i++) {
            const float r = Table::radius(i), x = r / DISK_SCALE;
            const float spheres = softened(model.halo.massInside(r) + model.bulge.massInside(r), r);
            model.gravityAt[i] = spheres + softened(model.diskMass * (1.f - (1.f + x) * std::exp(-x)), r);
            model.circularSpeed[i] = std::sqrt(std::max(r * (spheres + diskGravity(model, r)), 0.f));
        }

        float potential = -G * mass / HALO_EDGE;
        for (int i = Table::SIZE - 1; i >= 0; i--) {
            model.escapeSpeed[i] = std::sqrt(-2.f * potential);
            if (i > 0) {
                potential -= 0.5f * (model.gravityAt[i] + model.gravityAt[i - 1]) * (Table::radius(i) - Table::radius(i - 1));
            }
        }

        // kappa^2 = r d(omega^2)/dr + 4 omega^2, where the logarithmic spacing gives r d/dr
        const float logStep = std::log(HALO_EDGE / Table::FIRST) / (Table::SIZE - 1);
        const auto squaredOmega = [&](int i) { return Sphere::square(model.circularSpeed[i] / Table::radius(i)); };
        for (int i = 0; i < Table::SIZE; i++) {
            const int before = std::max(i - 1, 0), after = std::min(i + 1, Table::SIZE - 1);
            const float slope = (squaredOmega(after) - squaredOmega(before)) / (static_cast<float>(after - before) * logStep);
            model.epicyclic[i] = std::sqrt(std::max(slope + 4.f * squaredOmega(i), squaredOmega(i)));
        }
        return model;
    }

    // Radial velocity dispersion that supports the sphere:
    // sigma^2(r) = 1/density(r) * integral of density * gravity from r outwards
    Table jeansDispersion(const Model &model, const Sphere &sphere) {
        Table dispersion;
        float pressure = 0.f;
        for (int i = Table::SIZE - 2; i >= 0; i--) {
            const float r = Table::radius(i), next = Table::radius(i + 1);
            pressure += 0.5f * (next - r) * (sphere.density(r) * model.gravityAt[i] + sphere.density(next) * model.gravityAt[i + 1]);
            dispersion[i] = sphere.density(r) > 0.f ? std::sqrt(pressure / sphere.density(r)) : 0.f;
        }
        return dispersion;
    }

    glm::vec3 randomDirection(std::mt19937 &rng) {
        std::uniform_real_distribution<float> unit(0.f, 1.f);
        const float z = 2.f * unit(rng) - 1.f, angle = glm::two_pi<float>() * unit(rng);
        const float planar = std::sqrt(std::max(1.f - z * z, 0.f));
        return {planar * std::cos(angle), planar * std::sin(angle), z};
    }

    // Draws velocities until one is slow enough to stay in the galaxy
    glm::vec3 boundVelocity(float escapeSpeed, const std::function<glm::vec3()> &draw) {
        glm::vec3 velocity(0.f);
        for (int attempt = 0; attempt < 100; attempt++) {
            velocity = draw();
            if (glm::length(velocity) < 0.95f * escapeSpeed) return velocity;
        }
        return velocity * (0.95f * escapeSpeed / glm::length(velocity));
    }

    void addSphere(std::vector<Particle> &particles, size_t count, const Model &model, const Sphere &sphere,
                   ParticleKind kind, std::mt19937 &rng) {
        std::uniform_real_distribution<float> unit(0.f, 1.f);
        std::normal_distribution<float> normal;
        const Table dispersion = jeansDispersion(model, sphere);
        const size_t first = particles.size();
        float expected = 0.f, actual = 0.f;
        for (size_t i = 0; i < count; i++) {
            const float r = sphere.randomRadius(unit(rng)), sigma = dispersion.at(r);
            const glm::vec3 velocity = boundVelocity(model.escapeSpeed.at(r), [&] {
                return sigma * glm::vec3(normal(rng), normal(rng), normal(rng));
            });
            particles.push_back({randomDirection(rng) * r, velocity, sphere.mass / static_cast<float>(count), kind});
            expected += 3.f * sigma * sigma;
            actual += glm::dot(velocity, velocity);
        }
        // Rejecting the fastest particles removed a few percent of the kinetic energy
        const float correction = actual > 0.f ? std::sqrt(expected / actual) : 1.f;
        for (size_t i = first; i < particles.size(); i++) particles[i].velocity *= std::min(correction, 1.05f);
    }

    void addDisk(std::vector<Particle> &particles, size_t count, const Model &model, std::mt19937 &rng) {
        std::uniform_real_distribution<float> unit(1e-6f, 1.f - 1e-6f);
        std::normal_distribution<float> normal;

        // The dispersion falls with the square root of the surface density; Toomre's
        // criterion fixes its value at 2.5 scale lengths, where disks are least stable
        const float reference = 2.5f * DISK_SCALE;
        const float dispersionScale = TOOMRE_Q * 3.36f * G * surfaceDensity(model, reference)
            / model.epicyclic.at(reference) * std::exp(0.5f * reference / DISK_SCALE);

        for (size_t i = 0; i < count; i++) {
            float r;
            do {
                r = -DISK_SCALE * std::log(unit(rng) * unit(rng));
            } while (r > DISK_EDGE);
            const float angle = glm::two_pi<float>() * unit(rng);
            const glm::vec3 radial(std::cos(angle), std::sin(angle), 0.f), tangent(-radial.y, radial.x, 0.f);
            const float height = DISK_HEIGHT * std::atanh(2.f * unit(rng) - 1.f);

            const float circular = model.circularSpeed.at(r), omega = circular / r, kappa = model.epicyclic.at(r);
            const float sigma = std::min(dispersionScale * std::exp(-0.5f * r / DISK_SCALE), 0.5f * circular);
            const float ratio = 0.5f * kappa / omega;  // of the tangential dispersion to the radial one
            const float rotation = std::sqrt(std::max(0.f,
                circular * circular + sigma * sigma * (1.f - ratio * ratio - 2.f * r / DISK_SCALE)));
            const float verticalSigma = std::sqrt(glm::pi<float>() * G * surfaceDensity(model, r) * DISK_HEIGHT);

            const glm::vec3 velocity = boundVelocity(model.escapeSpeed.at(r), [&] {
                return radial * (sigma * normal(rng)) + tangent * (rotation + sigma * ratio * normal(rng))
                     + glm::vec3(0.f, 0.f, verticalSigma * normal(rng));
            });
            particles.push_back({radial * r + glm::vec3(0.f, 0.f, height), velocity,
                                 model.diskMass / static_cast<float>(count), ParticleKind::Star});
        }
    }
}

std::vector<Particle> createGalaxy(size_t count, float mass, std::mt19937 &rng) {
    const Model model = createModel(mass);
    const auto haloCount = static_cast<size_t>(HALO_PARTICLES * static_cast<float>(count));
    const auto bulgeCount = static_cast<size_t>(BULGE_PARTICLES * static_cast<float>(count));

    std::vector<Particle> particles;
    particles.reserve(count);
    addSphere(particles, haloCount, model, model.halo, ParticleKind::DarkMatter, rng);
    addSphere(particles, bulgeCount, model, model.bulge, ParticleKind::BulgeStar, rng);
    addDisk(particles, count - haloCount - bulgeCount, model, rng);

    // Random sampling leaves a small offset and drift
    glm::vec3 center(0.f), momentum(0.f);
    float total = 0.f;
    for (const Particle &p : particles) {
        center += p.position * p.mass;
        momentum += p.velocity * p.mass;
        total += p.mass;
    }
    for (Particle &p : particles) {
        p.position -= center / total;
        p.velocity -= momentum / total;
    }
    return particles;
}
