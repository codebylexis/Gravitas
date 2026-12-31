#ifndef N_BODY_DIAGNOSTICS_H
#define N_BODY_DIAGNOSTICS_H

#include "ParticleSystem.h"

struct Energy {
    double kinetic;
    double potential;
    double virial;  // sum of m * x · a. In equilibrium, 2 * kinetic = -virial

    double total() const { return kinetic + potential; }
    double virialRatio() const { return -2.0 * kinetic / virial; }
};

// Exact energy, summed over every pair in double precision. Leapfrog stores the velocities
// half a step behind the positions once the simulation has started; pass half the time step
// as `kick` to bring them to the same instant, or zero for initial conditions.
Energy measureEnergy(const ParticleSystem &particles, float squaredSoftening, float kick);

#endif //N_BODY_DIAGNOSTICS_H
