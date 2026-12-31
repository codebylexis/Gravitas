// Fast multipole method in Cartesian coordinates, following Dehnen (2002), "A hierarchical O(N)
// force calculation algorithm".
//
// The acceleration at x is the gradient of the sum of m_j g(x - y_j), where
//
//     g(r) = 1 / sqrt(|r|^2 + eps^2)
//
// Take a target cell with center a and a source cell with center b. The offset between two of
// their particles splits into a large part and two small ones:
//
//     x - y = R + d - s        R = a - b,   d = x - a,   s = y - b
//
// Below, n and m are triples of exponents: d^n = dx^i dy^j dz^k and n! = i! j! k!. The Taylor
// series of g around R is
//
//     g(R + d - s) = sum over n, m of  d^n/n!  *  (-s)^m/m!  *  D^(n+m) g(R)
//
// The target (d) and the source (s) are in separate factors. The sum over the sources can
// therefore be done once, and its result shared by all the targets:
//
//     P2M   moments of a leaf         M_m  = sum of m_j s_j^m / m!
//     M2M   children to parent        M'_n = sum over k <= n of  M_k t^(n-k)/(n-k)!
//     M2L   cell acts on cell         L_n  = sum over m of  (-1)^|m| M_m D^(n+m) g(R)
//     L2L   parent to child           L'_n = sum over k of  L_(n+k) t^k/k!
//     L2P   series to particle        a_x  = sum over n of  L_(n+x) d^n/n!
//     P2P   direct sum, for cells too close to each other
//
// Only the terms with |n| + |m| <= ORDER are kept. Swapping the two cells changes the sign of R,
// and with it the sign of every term of the force between them, so action equals reaction even
// though both are approximations, and momentum is conserved. Barnes-Hut lacks that symmetry.

#include "FastMultipole.h"
#include <algorithm>
#include <cmath>
#include <utility>
#include "Gravity.h"

namespace {
    constexpr int ORDER = FastMultipole::ORDER, TERMS = FastMultipole::TERMS;

    // Series are evaluated for this many cells or particles at a time, using SIMD
    constexpr int LANES = 8;
    using Lanes = std::array<float, LANES>;

    // Particles per leaf. Tuned on an Apple M1.
    constexpr int LEAF_SIZE = 64;

    // In the outskirts of a galaxy, a few stray particles can share a huge cell. A single series
    // is not accurate across such a cell, so it is split until each particle is alone.
    constexpr int SPARSE_LEAF_SIZE = 1;

    // A pair of distant cells with fewer pairs of particles than this is summed directly, which
    // is both faster and exact
    constexpr int MIN_PAIRS = 64;

    // The exponents of every term, sorted by degree, and how the terms relate to each other
    struct Terms {
        int exponents[TERMS][3] = {};
        int degree[TERMS] = {};
        int firstOfDegree[ORDER + 2] = {};
        int sum[TERMS][TERMS] = {};       // index of n + m, or -1 above the maximum degree
        int axis[TERMS] = {};             // an axis with a nonzero exponent
        int lower[TERMS] = {};            // index of n - axis
        int lowest[TERMS] = {};           // index of n - 2 * axis, or -1

        static constexpr int index(int i, int j, int k) {
            const int d = i + j + k, rest = j + k;
            return d * (d + 1) * (d + 2) / 6 + rest * (rest + 1) / 2 + k;
        }

        constexpr Terms() {
            for (int d = 0; d <= ORDER; d++) {
                firstOfDegree[d] = d * (d + 1) * (d + 2) / 6;
                for (int i = 0; i <= d; i++) {
                    for (int j = 0; i + j <= d; j++) {
                        const int n = index(i, j, d - i - j);
                        exponents[n][0] = i;
                        exponents[n][1] = j;
                        exponents[n][2] = d - i - j;
                        degree[n] = d;
                    }
                }
            }
            firstOfDegree[ORDER + 1] = TERMS;
            for (int n = 0; n < TERMS; n++) {
                for (int m = 0; m < TERMS; m++) {
                    sum[n][m] = degree[n] + degree[m] > ORDER ? -1
                        : index(exponents[n][0] + exponents[m][0], exponents[n][1] + exponents[m][1], exponents[n][2] + exponents[m][2]);
                }
                if (n == 0) continue;
                int e[3] = {exponents[n][0], exponents[n][1], exponents[n][2]};
                axis[n] = e[0] > 0 ? 0 : e[1] > 0 ? 1 : 2;
                e[axis[n]]--;
                lower[n] = index(e[0], e[1], e[2]);
                e[axis[n]]--;
                lowest[n] = e[axis[n]] < 0 ? -1 : index(e[0], e[1], e[2]);
            }
        }
    };
    constexpr Terms T;

    // The error of an interaction is about theta^(ORDER+2) / (1-theta)^2 times its strength. A heavy
    // cell causes more of the total force, so it has to be accurate, while light ones can be
    // approximated sooner. Following Dehnen, the error is allowed to grow as mass^(-1/3) and
    // theta is what the user chose for a cell with all the mass.
    float openingAngle(float theta, float massFraction) {
        const auto error = [](float angle) {
            return std::pow(angle, static_cast<float>(ORDER + 2)) / ((1.f - angle) * (1.f - angle));
        };
        const float allowed = error(theta) / std::cbrt(massFraction);
        float low = theta, high = 1.f;
        for (int i = 0; i < 12; i++) {
            const float middle = 0.5f * (low + high);
            (error(middle) < allowed ? low : high) = middle;
        }
        return low;
    }

    // d^n / n! for every term n up to the given degree
    void powers(const Lanes (&d)[3], int degree, Lanes *result) {
        result[0].fill(1.f);
        for (int n = 1; n < T.firstOfDegree[degree + 1]; n++) {
            const Lanes &lower = result[T.lower[n]], &factor = d[T.axis[n]];
            const float scale = 1.f / static_cast<float>(T.exponents[n][T.axis[n]]);
            #pragma omp simd
            for (int l = 0; l < LANES; l++) result[n][l] = lower[l] * factor[l] * scale;
        }
    }

    FastMultipole::Series powers(const glm::vec3 &d) {
        FastMultipole::Series result;
        result[0] = 1.f;
        for (int n = 1; n < TERMS; n++) {
            result[n] = result[T.lower[n]] * d[T.axis[n]] / static_cast<float>(T.exponents[n][T.axis[n]]);
        }
        return result;
    }

    // The functions below are unrolled at compile time into plain arithmetic without loops or
    // table lookups, so that the compiler can vectorize the loop over the cells around them.
    using Values = float[TERMS];

    template <int N>
    inline void differentiate(Values &d, const float (&r)[3]) {
        d[N] = r[T.axis[N]] * d[T.lower[N]];
        if constexpr (T.lowest[N] >= 0) {
            d[N] += static_cast<float>(T.exponents[N][T.axis[N]] - 1) * d[T.lowest[N]];
        }
    }

    // From the derivatives of g_(m+1) to those of g_m. The terms are visited from high to low
    // degree, so the values that are still needed are intact.
    template <int COUNT, size_t... N>
    inline void differentiateAll(Values &d, const float (&r)[3], std::index_sequence<N...>) {
        (differentiate<COUNT - static_cast<int>(N)>(d, r), ...);
    }

    // All the derivatives D^n g(r). With u^2 = |r|^2 + eps^2 and
    //
    //     g_m = (-1)^m (2m-1)!! / u^(2m+1),     so that g_0 = g and d(g_m)/dx = x g_(m+1)
    //
    // differentiating x * g_(m+1) repeatedly gives the recursion
    //
    //     D^(n+x) g_m = x D^n g_(m+1) + n_x D^(n-x) g_(m+1)
    //
    // which starts at the highest m, where only the function itself is needed, and gains one
    // degree at each step. Softening only changes u.
    template <size_t... STEP>
    inline void derivatives(Values &d, const float (&r)[3], float squaredSoftening, std::index_sequence<STEP...>) {
        const float inverse2 = 1.f / (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + squaredSoftening);
        float g[ORDER + 1];
        g[0] = std::sqrt(inverse2);
        ((g[STEP + 1] = g[STEP] * inverse2 * static_cast<float>(-1 - 2 * static_cast<int>(STEP))), ...);

        d[0] = g[ORDER];
        ((differentiateAll<T.firstOfDegree[STEP + 2] - 1>(d, r, std::make_index_sequence<T.firstOfDegree[STEP + 2] - 1>()),
          d[0] = g[ORDER - 1 - STEP]), ...);
    }

    // L_n = sum over m of M_m D^(n+m), for one n
    template <int N, size_t... M>
    inline float fieldTerm(const Lanes *moment, int lane, const Values &d, std::index_sequence<M...>) {
        // Skips the moments of degree one, which are zero
        return moment[0][lane] * d[N] + (0.f + ... + (moment[M + 4][lane] * d[T.sum[N][M + 4]]));
    }

    constexpr size_t momentsAfterDegreeOne(int n) {
        return static_cast<size_t>(std::max(T.firstOfDegree[ORDER - T.degree[n] + 1] - 4, 0));
    }

    // The constant term is the potential, which the forces don't need
    template <size_t... N>
    inline void addFieldTerms(Lanes *field, const Lanes *moment, int lane, const Values &d, std::index_sequence<N...>) {
        ((field[N + 1][lane] += fieldTerm<N + 1>(moment, lane, d, std::make_index_sequence<momentsAfterDegreeOne(N + 1)>())), ...);
    }

    // M2L for several pairs of cells
    void interact(const Lanes (&r)[3], const Lanes *moment, float squaredSoftening, Lanes *field) {
        #pragma omp simd
        for (int l = 0; l < LANES; l++) {
            const float offset[3] = {r[0][l], r[1][l], r[2][l]};
            Values d;
            derivatives(d, offset, squaredSoftening, std::make_index_sequence<ORDER>());
            addFieldTerms(field, moment, l, d, std::make_index_sequence<TERMS - 1>());
        }
    }

    // L2L: the same field, expanded around a point displaced by t
    FastMultipole::Series shift(const FastMultipole::Series &local, const glm::vec3 &t) {
        const FastMultipole::Series power = powers(t);
        FastMultipole::Series result{};
        for (int n = 1; n < TERMS; n++) {
            for (int k = 0; k < T.firstOfDegree[ORDER - T.degree[n] + 1]; k++) {
                result[n] += local[T.sum[n][k]] * power[k];
            }
        }
        return result;
    }
}

// Reused between cells to avoid allocating memory for each one
struct FastMultipole::Scratch {
    std::vector<int> stack, far, near;
    Bodies bodies;
};

FastMultipole::FastMultipole(float theta, int threads)
    : theta(theta), threads(threads), octree(theta, threads, false, LEAF_SIZE, SPARSE_LEAF_SIZE) {}

void FastMultipole::computeForces(ParticleSystem &particles, float softening) {
    squaredSoftening = softening;
    octree.build(particles);
    computeMoments();
    std::fill(particles.getForces().begin(), particles.getForces().end(), glm::vec4(0.f));

    // The top of the tree is processed on one thread. It leaves a job for each subtree that is
    // small enough, and those don't depend on each other.
    const int n = static_cast<int>(particles.size());
    const int jobSize = threads > 1 ? std::max(n / (32 * threads), LEAF_SIZE) : n;
    std::vector<Job> jobs;
    Job root{0, {}, {0}};
    if (n <= jobSize) {
        jobs.push_back(root);
    } else {
        Scratch scratch;
        descend(particles, root, scratch, &jobs, jobSize);
    }

    #pragma omp parallel num_threads(threads)
    {
        Scratch scratch;
        #pragma omp for schedule(dynamic)
        for (int i = 0; i < static_cast<int>(jobs.size()); i++) {
            descend(particles, jobs[i], scratch, nullptr, 0);
        }
    }
}

/**
 * P2M and M2M, plus the radius of each cell. The moments are stored with the sign (-1)^|m| that
 * M2L needs. Those of degree one vanish, because they are taken around the center of mass.
 */
void FastMultipole::computeMoments() {
    const auto &nodes = octree.getNodes();
    const Bodies &bodies = octree.getBodies();
    moments.resize(nodes.size());
    radii.resize(nodes.size());
    reaches.resize(nodes.size());

    const auto computeCell = [&](int i) {
        const Octree::Node &node = nodes[i];
        Series &cell = moments[i];
        cell.fill(0.f);
        float radius = 0.f;

        if (node.isLeaf()) {
            for (int j = node.begin; j < node.end; j++) {
                const glm::vec3 s = glm::vec3(bodies.x[j], bodies.y[j], bodies.z[j]) - node.centerOfMass;
                const Series power = powers(-s);
                for (int m = 0; m < TERMS; m++) cell[m] += G * bodies.mass[j] * power[m];
                radius = std::max(radius, glm::length(s));
            }
        } else {
            for (int c = node.firstChild; c < node.firstChild + node.childCount; c++) {
                const glm::vec3 t = nodes[c].centerOfMass - node.centerOfMass;
                const Series power = powers(-t);
                for (int k = 0; k < TERMS; k++) {
                    for (int m = 0; m < T.firstOfDegree[ORDER - T.degree[k] + 1]; m++) {
                        cell[T.sum[k][m]] += moments[c][k] * power[m];
                    }
                }
                radius = std::max(radius, glm::length(t) + radii[c]);
            }
            // Adding up distances overestimates the radius; the corner of the box is a limit too
            const glm::vec3 corner = glm::max(node.high - node.centerOfMass, node.centerOfMass - node.low);
            radius = std::min(radius, glm::length(corner));
        }
        for (int m = 1; m < 4; m++) cell[m] = 0.f;
        radii[i] = radius;
        reaches[i] = radius / openingAngle(theta, node.mass / nodes[0].mass);
    };

    // Going up level by level finds the children finished
    const auto &levels = octree.getLevels();
    for (size_t level = levels.size() - 1; level-- > 0;) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 16) if(levels[level + 1] - levels[level] > 64)
        for (int i = levels[level]; i < levels[level + 1]; i++) computeCell(i);
    }
}

/**
 * Accounts for all the sources of a cell, then continues with its children. Each source is
 *   - far enough: added to the local series (M2L), or directly if there are few particles
 *   - too close, and both are leaves: added directly (P2P)
 *   - otherwise, the larger of the two is split
 * The decision is the same seen from either cell, which momentum conservation depends on.
 */
void FastMultipole::descend(ParticleSystem &particles, Job &job, Scratch &scratch, std::vector<Job> *jobs, int jobSize) const {
    const auto &nodes = octree.getNodes();
    const int target = job.cell;
    const Octree::Node &cell = nodes[target];
    std::vector<int> remaining;  // to be split between the children

    scratch.far.clear();
    scratch.near.clear();
    scratch.stack = job.sources;
    while (!scratch.stack.empty()) {
        const int source = scratch.stack.back();
        const Octree::Node &other = nodes[source];
        scratch.stack.pop_back();

        const glm::vec3 distance = cell.centerOfMass - other.centerOfMass;
        const auto pushChildren = [&](std::vector<int> &list) {
            for (int i = 0; i < other.childCount; i++) list.push_back(other.firstChild + i);
        };

        if (theta > 0.f && reaches[target] + reaches[source] < glm::length(distance)) {
            const long long pairs = static_cast<long long>(cell.size()) * other.size();
            (pairs < MIN_PAIRS ? scratch.near : scratch.far).push_back(source);
        } else if (cell.isLeaf() && other.isLeaf()) {
            scratch.near.push_back(source);
        } else if (source == target) {
            pushChildren(remaining);  // both are split at once
        } else if (cell.isLeaf() || (!other.isLeaf() && (radii[source] > radii[target]
                   || (radii[source] == radii[target] && source > target)))) {
            pushChildren(scratch.stack);
        } else {
            remaining.push_back(source);
        }
    }

    addField(target, scratch.far, job.local);
    addDirect(particles, target, scratch.near, scratch);
    if (cell.isLeaf()) {
        evaluate(particles, target, job.local);
        return;
    }

    for (int child = cell.firstChild; child < cell.firstChild + cell.childCount; child++) {
        Job next{child, shift(job.local, nodes[child].centerOfMass - cell.centerOfMass), remaining};
        if (jobs != nullptr && nodes[child].size() <= jobSize) {
            jobs->push_back(std::move(next));
        } else {
            descend(particles, next, scratch, jobs, jobSize);
        }
    }
}

// M2L. This is where most of the time goes, so several sources are processed together.
void FastMultipole::addField(int target, const std::vector<int> &sources, Series &local) const {
    const auto &nodes = octree.getNodes();
    const glm::vec3 center = nodes[target].centerOfMass;
    Lanes field[TERMS] = {};

    for (size_t first = 0; first < sources.size(); first += LANES) {
        Lanes r[3], moment[TERMS];
        for (int l = 0; l < LANES; l++) {
            // Unused lanes repeat the first source without mass
            const bool used = first + l < sources.size();
            const int source = sources[used ? first + l : first];
            const glm::vec3 offset = center - nodes[source].centerOfMass;
            for (int axis = 0; axis < 3; axis++) r[axis][l] = offset[axis];
            for (int m = 0; m < T.firstOfDegree[ORDER]; m++) moment[m][l] = used ? moments[source][m] : 0.f;
        }
        interact(r, moment, squaredSoftening, field);
    }
    for (int n = 1; n < TERMS; n++) {
        for (const float value : field[n]) local[n] += value;
    }
}

// P2P
void FastMultipole::addDirect(ParticleSystem &particles, int target, const std::vector<int> &sources, Scratch &scratch) const {
    if (sources.empty()) return;
    const auto &nodes = octree.getNodes();
    const Bodies &bodies = octree.getBodies();
    scratch.bodies.clear();
    for (const int source : sources) scratch.bodies.append(bodies, nodes[source].begin, nodes[source].end);

    for (int i = nodes[target].begin; i < nodes[target].end; i++) {
        const glm::vec3 position(bodies.x[i], bodies.y[i], bodies.z[i]);
        particles.getForces()[i] += glm::vec4(gravity(scratch.bodies, position, squaredSoftening), 0.f);
    }
}

// L2P: the gradient of the local series at each particle
void FastMultipole::evaluate(ParticleSystem &particles, int cell, const Series &local) const {
    const Octree::Node &node = octree.getNodes()[cell];
    const Bodies &bodies = octree.getBodies();

    for (int first = node.begin; first < node.end; first += LANES) {
        const int count = std::min(LANES, node.end - first);
        Lanes d[3] = {}, power[TERMS], acceleration[3] = {};
        for (int l = 0; l < count; l++) {
            d[0][l] = bodies.x[first + l] - node.centerOfMass.x;
            d[1][l] = bodies.y[first + l] - node.centerOfMass.y;
            d[2][l] = bodies.z[first + l] - node.centerOfMass.z;
        }
        powers(d, ORDER - 1, power);
        for (int axis = 0; axis < 3; axis++) {
            const int derivative = Terms::index(axis == 0, axis == 1, axis == 2);
            for (int n = 0; n < T.firstOfDegree[ORDER]; n++) {
                const float coefficient = local[T.sum[n][derivative]];
                #pragma omp simd
                for (int l = 0; l < LANES; l++) acceleration[axis][l] += coefficient * power[n][l];
            }
        }
        for (int l = 0; l < count; l++) {
            particles.getForces()[first + l] += glm::vec4(acceleration[0][l], acceleration[1][l], acceleration[2][l], 0.f);
        }
    }
}
