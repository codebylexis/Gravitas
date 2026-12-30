#ifndef N_BODY_PARTICLE_H
#define N_BODY_PARTICLE_H

#include <glm/glm.hpp>

// Initial state of one particle, as produced by the initializers
struct Particle {
    glm::vec3 position;
    glm::vec3 velocity;
    float mass;
};

#endif //N_BODY_PARTICLE_H
