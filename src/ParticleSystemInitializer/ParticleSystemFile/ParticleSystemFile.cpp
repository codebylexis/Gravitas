#include "ParticleSystemFile.h"
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <utility>

ParticleSystemFile::ParticleSystemFile(std::string filePath) : path(std::move(filePath)) {}

std::unique_ptr<ParticleSystem> ParticleSystemFile::generateParticles(glm::vec3) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Failed to open particle file: " + path);
    }

    std::string line;
    size_t expected = 0;
    std::getline(file, line);
    if (std::sscanf(line.c_str(), "Particle System with %zu particles", &expected) != 1 || expected == 0) {
        throw std::runtime_error(path + " must start with \"Particle System with N particles:\"");
    }

    // The mass is the last field of each particle. Other lines, such as the particle id
    // and the acceleration, are not needed: accelerations are recomputed from the positions.
    std::vector<Particle> particles;
    Particle current{glm::vec3(0.f), glm::vec3(0.f), 0.f};
    glm::vec3 v;
    while (particles.size() < expected && std::getline(file, line)) {
        if (std::sscanf(line.c_str(), " Position: (%f, %f, %f)", &v.x, &v.y, &v.z) == 3) {
            current.position = v;
        } else if (std::sscanf(line.c_str(), " Velocity: (%f, %f, %f)", &v.x, &v.y, &v.z) == 3) {
            current.velocity = v;
        } else if (std::sscanf(line.c_str(), " Mass: %f", &current.mass) == 1) {
            particles.push_back(current);
        }
    }
    if (particles.size() != expected) {
        throw std::runtime_error(path + " declares " + std::to_string(expected) + " particles but contains "
                                 + std::to_string(particles.size()));
    }
    return std::make_unique<ParticleSystem>(particles);
}
