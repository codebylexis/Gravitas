// Checks every solver against the brute-force reference and against known physics.
//
// Usage: solver_tests forces|orbit|energy|galaxy|files|gpu
// The gpu suite needs OpenGL 4.3 and is skipped (exit code 77) without it. Set
// GRAVITAS_OSMESA=1 to run it on Mesa's software renderer, which needs no display.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include "Diagnostics.h"
#include "Factory.h"
#include "Galaxy.h"
#include "Window.h"

namespace {
    constexpr float SOFTENING = 0.0935f;
    const glm::vec3 WORLD(5.f);
    int failures = 0;

    void check(bool ok, const std::string &what) {
        std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) failures++;
    }

    std::vector<glm::vec4> readBuffer(GLuint binding, size_t n) {
        GLint id;
        glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, binding, &id);
        std::vector<glm::vec4> data(n);
        glBindBuffer(GL_COPY_READ_BUFFER, id);
        glGetBufferSubData(GL_COPY_READ_BUFFER, 0, n * sizeof(glm::vec4), data.data());
        return data;
    }

    // Written separately from the solvers' own code, so that a mistake there is noticed
    glm::vec3 attraction(const glm::vec3 &offset, float mass) {
        return offset * mass / std::pow(glm::dot(offset, offset) + SOFTENING, 1.5f);
    }

    struct State { std::vector<glm::vec4> positions, velocities, masses, forces; };

    State simulate(Version version, const std::vector<Particle> &initial, int steps, float dt, float softening) {
        ParticleSystem system(initial);
        const auto solver = createSolver(version, dt, softening, static_cast<int>(system.size()));
        if (solver->usesGPU()) system.createBuffers(true);
        for (int i = 0; i < steps; i++) solver->updateParticlePositions(&system);
        if (!solver->usesGPU()) {
            return {system.getPositions(), system.getVelocities(), system.getMasses(), system.getForces()};
        }
        const size_t n = system.size();
        return {readBuffer(0, n), readBuffer(1, n), readBuffer(3, n), readBuffer(4, n)};
    }

    std::vector<Particle> toParticles(const ParticleSystem &system) {
        std::vector<Particle> particles;
        for (size_t i = 0; i < system.size(); i++) {
            particles.push_back({system.getPositions()[i], system.getVelocities()[i], system.getMasses()[i].x});
        }
        return particles;
    }

    // A dense cluster plus far away particles, like a galaxy after it collapses. Most
    // particles end up in very few octree cells.
    std::vector<Particle> clustered(int n) {
        std::mt19937 rng(2);
        std::normal_distribution<float> normal;
        std::vector<Particle> particles;
        for (int i = 0; i < n; i++) {
            const float spread = i % 10 == 0 ? 6.f : 0.3f;
            particles.push_back({WORLD * 0.5f + spread * glm::vec3(normal(rng), normal(rng), normal(rng)),
                                 glm::vec3(0.f), 125.f / n * (0.5f + 0.1f * (i % 11))});
        }
        return particles;
    }

    // Compares the forces of one step with the exact sum. The time step is zero, so the
    // positions don't change; reading them back handles solvers that reorder particles.
    void checkForces(Version version, const std::string &name, const std::vector<Particle> &particles,
                     double maxMean, double maxWorst) {
        const State s = simulate(version, particles, 1, 0.f, SOFTENING);
        const int n = static_cast<int>(particles.size());
        double sum = 0.0, worst = 0.0, mass = 0.0, expectedMass = 0.0;

        #pragma omp parallel for reduction(+: sum) reduction(max: worst)
        for (int i = 0; i < n; i++) {
            glm::vec3 exact(0.f);
            for (int j = 0; j < n; j++) {
                if (i != j) exact += attraction(glm::vec3(s.positions[j] - s.positions[i]), s.masses[j].x);
            }
            const double scale = glm::length(exact);
            const double error = scale > 0.0 ? glm::length(glm::vec3(s.forces[i]) - exact) / scale : 0.0;
            sum += error;
            worst = std::max(worst, error);
        }
        for (int i = 0; i < n; i++) {
            // Weighting by position detects masses assigned to the wrong particle
            mass += static_cast<double>(s.masses[i].x) * glm::length(glm::vec3(s.positions[i]));
            expectedMass += static_cast<double>(particles[i].mass) * glm::length(particles[i].position);
        }

        char text[200];
        std::snprintf(text, sizeof(text), "v%d %-14s n=%-6d force error: mean %.4f%%, worst %.3f%%",
                      version, name.c_str(), n, 100.0 * sum / n, 100.0 * worst);
        check(sum / n <= maxMean && worst <= maxWorst && std::abs(mass / expectedMass - 1.0) < 1e-4, text);
    }

    void checkAllForces(const std::vector<Version> &versions) {
        const char *names[] = {"", "cube", "galaxy", "lagrange", "sphere", "ball", "cube surface", "collision"};
        for (const Version version : versions) {
            const bool barnesHut = version >= BARNES_HUT_CPU_SEQ;
            // Barnes-Hut is an approximation. With theta = 0.5 the CPU solvers, which use
            // quadrupoles, stay below 0.2% on average. v7 only uses the total mass of a node.
            const bool quadrupoles = barnesHut && version != BARNES_HUT_GPU_PARALLEL;
            const double mean = quadrupoles ? 0.002 : barnesHut ? 0.04 : 1e-5;
            const double worst = quadrupoles ? 0.03 : barnesHut ? 0.15 : 1e-3;

            for (int type = CUBE; type <= COLLISION; type++) {
                const auto initializer = createInitializer(static_cast<InitializationType>(type), 3000, 7);
                checkForces(version, names[type], toParticles(*initializer->generateParticles(WORLD)), mean, worst);
            }
            for (const int n : {1, 2, 3, 9, 100, 1025}) checkForces(version, "clustered", clustered(n), mean, worst);
            checkForces(version, "clustered", clustered(12000), mean, worst);

            // Coincident particles must not hang or crash the tree builders
            std::vector<Particle> same(500, Particle{glm::vec3(1.f), glm::vec3(0.f), 1.f});
            same.push_back({glm::vec3(4.f), glm::vec3(0.f), 1.f});
            checkForces(version, "coincident", same, 1e-3, 1e-3);
        }
    }

    // Two bodies on a circular orbit of radius 1/2 for about 11 revolutions. A correct
    // leapfrog integrator keeps the energy and the separation almost constant.
    void checkOrbit(Version version) {
        const float speed = std::sqrt(0.5f);
        const std::vector<Particle> pair = {
            {{2.f, 2.5f, 2.5f}, {0.f, speed, 0.f}, 1.f}, {{3.f, 2.5f, 2.5f}, {0.f, -speed, 0.f}, 1.f}};
        const State s = simulate(version, pair, 5000, 0.01f, 1e-6f);
        const double separation = glm::length(glm::vec3(s.positions[0] - s.positions[1]));
        const double kinetic = 0.5 * (glm::dot(glm::vec3(s.velocities[0]), glm::vec3(s.velocities[0]))
                                    + glm::dot(glm::vec3(s.velocities[1]), glm::vec3(s.velocities[1])));
        const double energy = kinetic - 1.0 / separation;
        char text[160];
        std::snprintf(text, sizeof(text), "v%d two-body orbit after 5000 steps: separation %.4f (1), energy %.4f (-0.5)",
                      version, separation, energy);
        check(std::abs(separation - 1.0) < 0.01 && std::abs(energy + 0.5) < 0.01, text);
    }

    // A cold sphere collapses, which is hard on the integrator and on the approximation
    void checkEnergy() {
        for (const Version version : {PP_CPU_PARALLEL, BARNES_HUT_CPU_PARALLEL}) {
            const auto system = createInitializer(SPHERE, 5000, 1)->generateParticles(WORLD);
            const auto solver = createSolver(version, 0.001f, SOFTENING, 5000);
            const double initial = measureEnergy(*system, SOFTENING, 0.f).total();
            for (int i = 0; i < 1000; i++) solver->updateParticlePositions(system.get());
            const double drift = measureEnergy(*system, SOFTENING, 0.0005f).total() / initial - 1.0;
            char text[120];
            std::snprintf(text, sizeof(text), "v%d energy drift after 1000 steps of a collapsing sphere: %.4f%%", version, 100.0 * drift);
            check(std::abs(drift) < 0.005, text);
        }
    }

    // Radius that contains half of the stars of the disk
    float diskRadius(const ParticleSystem &system) {
        std::vector<float> radii;
        for (const glm::vec4 &p : system.getPositions()) {
            if (p.w == static_cast<float>(ParticleKind::Star)) radii.push_back(glm::length(glm::vec2(p) - glm::vec2(WORLD) * 0.5f));
        }
        std::nth_element(radii.begin(), radii.begin() + radii.size() / 2, radii.end());
        return radii[radii.size() / 2];
    }

    void checkGalaxy() {
        char text[160];
        for (unsigned int seed = 1; seed <= 8; seed++) {
            const auto system = createInitializer(GALAXY, 10000, seed)->generateParticles(WORLD);
            const double ratio = measureEnergy(*system, GALAXY_SQUARED_SOFTENING, 0.f).virialRatio();
            std::snprintf(text, sizeof(text), "galaxy with seed %u starts in equilibrium: 2K/|W| = %.3f (1)", seed, ratio);
            check(std::abs(ratio - 1.0) < 0.05, text);
        }
        // Six time units are about five rotations at two disk scale lengths
        const auto system = createInitializer(GALAXY, 10000, 1)->generateParticles(WORLD);
        const auto solver = createSolver(BARNES_HUT_CPU_PARALLEL, 0.004f, GALAXY_SQUARED_SOFTENING, 10000);
        const float before = diskRadius(*system);
        for (int i = 0; i < 1500; i++) solver->updateParticlePositions(system.get());
        const float after = diskRadius(*system);
        std::snprintf(text, sizeof(text), "disk keeps its size for 1500 steps: half of the stars within %.3f, then %.3f", before, after);
        check(std::abs(after / before - 1.f) < 0.1f, text);
    }

    void checkFiles() {
        const std::string path = "particle_file_test.txt";
        const auto load = [&](const std::string &content) {
            std::ofstream(path) << content;
            return createInitializer(SYSTEM_FILE, 0, 0, path)->generateParticles(WORLD);
        };
        const auto rejects = [&](const std::string &content) {
            try { load(content); } catch (const std::exception &) { return true; }
            return false;
        };
        const std::string body = "Particle ID: 0\nPosition: (5.5, -4.25, 3e-1)\nVelocity: (-1, 2, 0)\n"
                                 "Acceleration: (0, 0, 0)\nMass: 0.625\n";
        const auto system = load("Particle System with 1 particles:\n" + body);
        check(system->size() == 1 && glm::vec3(system->getPositions()[0]) == glm::vec3(5.5f, -4.25f, 0.3f)
              && glm::vec3(system->getVelocities()[0]) == glm::vec3(-1.f, 2.f, 0.f)
              && system->getMasses()[0].x == 0.625f, "particle file is read correctly");
        check(rejects("Particle System with 2 particles:\n" + body), "truncated file is rejected");
        check(rejects("hello\n"), "unrelated file is rejected");
        std::remove(path.c_str());
    }

    int runGpuSuite() {
        const bool osmesa = std::getenv("GRAVITAS_OSMESA") != nullptr;
        if (osmesa) glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_NULL);
        if (!glfwInit()) {
            std::puts("skipped: no display");
            return 77;
        }
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        if (osmesa) glfwWindowHint(GLFW_CONTEXT_CREATION_API, GLFW_OSMESA_CONTEXT_API);
        std::unique_ptr<Window> window;
        try {
            window = std::make_unique<Window>(glm::ivec2(64, 64), "tests", true);
        } catch (const std::exception &error) {
            std::printf("skipped: %s\n", error.what());
            return 77;
        }
        std::printf("OpenGL %s\n", reinterpret_cast<const char *>(glGetString(GL_VERSION)));
        const std::vector<Version> versions = {PP_GPU_PARALLEL, PP_GPU_OPTIMIZED, BARNES_HUT_GPU_PARALLEL};
        checkAllForces(versions);
        for (const Version version : versions) checkOrbit(version);
        check(glGetError() == GL_NO_ERROR, "no OpenGL errors");
        return failures == 0 ? 0 : 1;
    }
}

int main(int argc, char *argv[]) {
    const std::string suite = argc > 1 ? argv[1] : "";
    const std::vector<Version> cpu = {PP_CPU_SEQUENTIAL, PP_CPU_PARALLEL, BARNES_HUT_CPU_SEQ, BARNES_HUT_CPU_PARALLEL};

    if (suite == "forces") checkAllForces(cpu);
    else if (suite == "orbit") for (const Version version : cpu) checkOrbit(version);
    else if (suite == "energy") checkEnergy();
    else if (suite == "galaxy") checkGalaxy();
    else if (suite == "files") checkFiles();
    else if (suite == "gpu") return runGpuSuite();
    else {
        std::puts("Usage: solver_tests forces|orbit|energy|galaxy|files|gpu");
        return 2;
    }
    return failures == 0 ? 0 : 1;
}
