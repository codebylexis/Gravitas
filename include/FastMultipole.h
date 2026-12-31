#ifndef N_BODY_FASTMULTIPOLE_H
#define N_BODY_FASTMULTIPOLE_H

#include <array>
#include <vector>
#include "Octree.h"
#include "ParticleSystem.h"

// Fast multipole method, O(n).
//
// Barnes-Hut computes the pull of distant cells on each particle. Here, the pull of a distant
// cell on a whole cell is computed once, as a Taylor series that every particle inside shares.
// See FastMultipole.cpp for the derivation.
class FastMultipole {
public:
    // Highest total degree kept in the series
    static constexpr int ORDER = 5;

    // Coefficients of a polynomial of that degree in x, y and z
    static constexpr int TERMS = (ORDER + 1) * (ORDER + 2) * (ORDER + 3) / 6;
    using Series = std::array<float, TERMS>;

    // Two cells interact through a series if the sum of their radii is less than about theta
    // times their distance. That is for the heaviest cells; lighter ones may be closer. Zero
    // gives the exact sum.
    FastMultipole(float theta, int threads);

    // Writes the acceleration of every particle. The particles are reordered.
    void computeForces(ParticleSystem &particles, float squaredSoftening);

private:
    // Work left for the subtree of one cell
    struct Job {
        int cell;
        Series local;              // field of all the cells already accounted for
        std::vector<int> sources;  // cells that still have to be accounted for
    };
    struct Scratch;

    float theta;
    int threads;
    float squaredSoftening = 0.f;
    Octree octree;
    std::vector<Series> moments;  // of each cell, around its center of mass
    std::vector<float> radii;     // from the center of mass to beyond the farthest particle
    std::vector<float> reaches;   // radius divided by the opening angle of the cell

    void computeMoments();
    void descend(ParticleSystem &particles, Job &job, Scratch &scratch, std::vector<Job> *jobs, int jobSize) const;
    void addField(int target, const std::vector<int> &sources, Series &local) const;
    void addDirect(ParticleSystem &particles, int target, const std::vector<int> &sources, Scratch &scratch) const;
    void evaluate(ParticleSystem &particles, int cell, const Series &local) const;
};

#endif //N_BODY_FASTMULTIPOLE_H
