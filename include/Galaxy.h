#ifndef N_BODY_GALAXY_H
#define N_BODY_GALAXY_H

#include <random>
#include <vector>
#include "Particle.h"

// Softening the galaxies are set up for: a tenth of the length scale of the disk
constexpr float GALAXY_SQUARED_SOFTENING = 0.0025f;

// Builds a disk galaxy in equilibrium: an exponential disk of stars and a small bulge inside
// a halo of dark matter, which has most of the mass and half of the particles.
//
// The galaxy is centered on the origin at rest, and rotates around the z axis.
std::vector<Particle> createGalaxy(size_t count, float mass, std::mt19937 &rng);

#endif //N_BODY_GALAXY_H
