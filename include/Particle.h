#ifndef N_BODY_PARTICLE_H
#define N_BODY_PARTICLE_H

#include <glm/glm.hpp>

// What a particle represents. It only affects how it is drawn; the values are also used by
// the shaders.
enum class ParticleKind { Star = 0, CompanionStar = 1, BulgeStar = 2, DarkMatter = 3 };

// Initial state of one particle, as produced by the initializers
struct Particle {
    glm::vec3 position;
    glm::vec3 velocity;
    float mass;
    ParticleKind kind = ParticleKind::Star;
};

#endif //N_BODY_PARTICLE_H
