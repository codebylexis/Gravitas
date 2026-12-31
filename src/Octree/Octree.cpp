// Barnes-Hut octree of the CPU solvers. See Octree.h for the overall design.

#include "Octree.h"
#include <algorithm>
#include <array>
#include <limits>

namespace {
    // Particles that share one tree walk. Larger groups need fewer walks but add direct
    // interactions; this was the fastest on an Apple M1.
    constexpr int kGroupSize = 128;

    // Nodes with fewer particles are never approximated: summing them directly is cheaper
    constexpr int kMinApproximated = 4;

    // Cells this many levels above the typical one count as sparse. Each level is a factor of
    // two in size, and of eight in volume.
    constexpr int kSparseLevels = 1;

    // Three coordinates of 21 bits fill a 64-bit code
    constexpr int kMaxDepth = 21;

    // Inserts two zero bits before each of the lowest 21 bits
    uint64_t spreadBits(uint64_t v) {
        v = (v | v << 32) & 0x001f00000000ffffull;
        v = (v | v << 16) & 0x001f0000ff0000ffull;
        v = (v | v << 8) & 0x100f00f00f00f00full;
        v = (v | v << 4) & 0x10c30c30c30c30c3ull;
        return (v | v << 2) & 0x1249249249249249ull;
    }

    // Stable radix sort of the codes, moving the values along with them
    void radixSort(std::vector<uint64_t> &codes, std::vector<int> &values,
                   std::vector<uint64_t> &codesBuffer, std::vector<int> &valuesBuffer, int threads) {
        constexpr int bits = 11, buckets = 1 << bits;
        const size_t n = codes.size();
        // Small inputs are not worth splitting
        const int blocks = n < 4096 ? 1 : threads;
        const auto blockStart = [&](int block) { return n * block / blocks; };
        std::vector<std::array<int, buckets>> offsets(blocks);

        for (int shift = 0; shift < 3 * kMaxDepth; shift += bits) {
            #pragma omp parallel for num_threads(blocks) schedule(static, 1)
            for (int b = 0; b < blocks; b++) {
                offsets[b].fill(0);
                for (size_t i = blockStart(b); i < blockStart(b + 1); i++) {
                    offsets[b][codes[i] >> shift & (buckets - 1)]++;
                }
            }
            int sum = 0;
            for (int digit = 0; digit < buckets; digit++) {
                for (int b = 0; b < blocks; b++) {
                    const int count = offsets[b][digit];
                    offsets[b][digit] = sum;
                    sum += count;
                }
            }
            #pragma omp parallel for num_threads(blocks) schedule(static, 1)
            for (int b = 0; b < blocks; b++) {
                for (size_t i = blockStart(b); i < blockStart(b + 1); i++) {
                    const int target = offsets[b][codes[i] >> shift & (buckets - 1)]++;
                    codesBuffer[target] = codes[i];
                    valuesBuffer[target] = values[i];
                }
            }
            codes.swap(codesBuffer);
            values.swap(valuesBuffer);
        }
    }
}

// Everything that acts on one group of particles
struct Octree::InteractionLists {
    Bodies bodies;                                // particles, summed directly
    Bodies cells;                                 // centers of mass of approximated nodes
    std::vector<float> xx, yy, zz, xy, xz, yz;    // and their second moments
    std::vector<int> stack;

    void clear() {
        bodies.clear();
        cells.clear();
        for (auto *v : {&xx, &yy, &zz, &xy, &xz, &yz}) v->clear();
    }

    void addCell(const Node &node) {
        cells.append(node.centerOfMass, node.mass);
        xx.push_back(node.xx);
        yy.push_back(node.yy);
        zz.push_back(node.zz);
        xy.push_back(node.xy);
        xz.push_back(node.xz);
        yz.push_back(node.yz);
    }

    // Monopole and quadrupole terms of the cells. They are the zeroth and second order of the
    // Taylor series of the softened potential around each center of mass; the first order
    // vanishes there.
    glm::vec3 cellGravity(const glm::vec3 &position, float squaredSoftening) const {
        const float *x = cells.x.data(), *y = cells.y.data(), *z = cells.z.data(), *mass = cells.mass.data();
        const float *sxx = xx.data(), *syy = yy.data(), *szz = zz.data();
        const float *sxy = xy.data(), *sxz = xz.data(), *syz = yz.data();
        const float px = position.x, py = position.y, pz = position.z;
        const int count = static_cast<int>(cells.size());
        float ax = 0.f, ay = 0.f, az = 0.f;

        #pragma omp simd reduction(+: ax, ay, az)
        for (int j = 0; j < count; j++) {
            const float dx = x[j] - px, dy = y[j] - py, dz = z[j] - pz;
            const float inverse2 = 1.f / (dx * dx + dy * dy + dz * dz + squaredSoftening);
            const float inverse3 = inverse2 * std::sqrt(inverse2);
            const float inverse5 = inverse3 * inverse2;
            const float sx = sxx[j] * dx + sxy[j] * dy + sxz[j] * dz;
            const float sy = sxy[j] * dx + syy[j] * dy + syz[j] * dz;
            const float sz = sxz[j] * dx + syz[j] * dy + szz[j] * dz;
            const float dsd = dx * sx + dy * sy + dz * sz;
            const float trace = sxx[j] + syy[j] + szz[j];
            const float radial = mass[j] * inverse3 + (7.5f * dsd * inverse2 - 1.5f * trace) * inverse5;
            ax += radial * dx - 3.f * inverse5 * sx;
            ay += radial * dy - 3.f * inverse5 * sy;
            az += radial * dz - 3.f * inverse5 * sz;
        }
        return glm::vec3(ax, ay, az) * G;
    }
};

Octree::Octree(float theta, int threads, bool quadrupoles, int leafSize, int sparseLeafSize)
    : theta(theta), threads(threads), quadrupoles(quadrupoles),
      leafSize(leafSize), sparseLeafSize(sparseLeafSize) {}

void Octree::build(ParticleSystem &particles) {
    sortParticles(particles);
    bodies.load(particles);
    splitNodes();

    // Children are always one level deeper, so going up level by level finds them finished
    for (size_t level = levels.size() - 1; level-- > 0;) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 64) if(levels[level + 1] - levels[level] > 256)
        for (int i = levels[level]; i < levels[level + 1]; i++) {
            computeMoments(nodes[i]);
        }
    }
    findGroups();
}

void Octree::sortParticles(ParticleSystem &particles) {
    const auto &positions = particles.getPositions();
    const int n = static_cast<int>(particles.size());

    glm::vec3 low(std::numeric_limits<float>::max()), high(std::numeric_limits<float>::lowest());
    for (const glm::vec4 &position : positions) {
        low = glm::min(low, glm::vec3(position));
        high = glm::max(high, glm::vec3(position));
    }
    const glm::vec3 extent = high - low;
    const float side = std::max({extent.x, extent.y, extent.z, std::numeric_limits<float>::min()});
    constexpr float cells = 1 << kMaxDepth;

    codes.resize(n);
    codesBuffer.resize(n);
    order.resize(n);
    orderBuffer.resize(n);

    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < n; i++) {
        const glm::vec3 cell = glm::min((glm::vec3(positions[i]) - low) / side * cells, cells - 1.f);
        codes[i] = spreadBits(static_cast<uint64_t>(cell.x)) << 2 | spreadBits(static_cast<uint64_t>(cell.y)) << 1
                 | spreadBits(static_cast<uint64_t>(cell.z));
        order[i] = i;
    }
    radixSort(codes, order, codesBuffer, orderBuffer, threads);
    particles.reorder(order, threads);
}

/**
 * Depth of the smallest cell that holds more than leafSize particles around a typical particle:
 * the median over a sample. Particles that share a cell share the start of their code.
 */
int Octree::findTypicalDepth() const {
    const size_t n = codes.size(), span = static_cast<size_t>(leafSize);
    if (n <= span) return 0;
    std::vector<int> depths;
    const size_t step = std::max<size_t>((n - span) / 1000, 1);
    for (size_t i = 0; i < n - span; i += step) {
        int depth = 0;
        while (depth < kMaxDepth && (codes[i] ^ codes[i + span]) >> 3 * (kMaxDepth - 1 - depth) == 0) depth++;
        depths.push_back(depth);
    }
    std::nth_element(depths.begin(), depths.begin() + depths.size() / 2, depths.end());
    return depths[depths.size() / 2];
}

/**
 * Creates the nodes one level at a time. Each level first counts the children of its nodes,
 * then a running sum tells every node where to write them.
 */
void Octree::splitNodes() {
    nodes.clear();
    nodes.push_back({});
    nodes[0].end = static_cast<int>(codes.size());
    levels.assign({0, 1});

    const int sparseDepth = findTypicalDepth() - kSparseLevels;

    std::vector<int> firstChild;
    for (int depth = 0; depth < kMaxDepth; depth++) {
        const int levelStart = levels[depth], levelEnd = levels[depth + 1], count = levelEnd - levelStart;
        const int shift = 3 * (kMaxDepth - 1 - depth);
        const int maxLeafSize = depth < sparseDepth ? sparseLeafSize : leafSize;

        // Calls action(begin, end) for each octant of the node that contains particles
        const auto forEachOctant = [&](const Node &node, const auto &action) {
            if (node.size() <= maxLeafSize) return;
            for (int begin = node.begin; begin < node.end;) {
                const uint64_t octant = codes[begin] >> shift;
                const auto last = std::upper_bound(codes.begin() + begin, codes.begin() + node.end, octant,
                    [&](uint64_t value, uint64_t code) { return value < code >> shift; });
                const int end = static_cast<int>(last - codes.begin());
                action(begin, end);
                begin = end;
            }
        };

        firstChild.assign(count + 1, 0);
        #pragma omp parallel for num_threads(threads) schedule(static) if(count > 256)
        for (int i = 0; i < count; i++) {
            forEachOctant(nodes[levelStart + i], [&](int, int) { firstChild[i + 1]++; });
        }
        firstChild[0] = levelEnd;
        for (int i = 0; i < count; i++) firstChild[i + 1] += firstChild[i];
        if (firstChild[count] == levelEnd) return;  // every node was a leaf

        nodes.resize(firstChild[count]);
        #pragma omp parallel for num_threads(threads) schedule(static) if(count > 256)
        for (int i = 0; i < count; i++) {
            Node &node = nodes[levelStart + i];
            node.firstChild = firstChild[i];
            node.childCount = firstChild[i + 1] - firstChild[i];
            int child = node.firstChild;
            forEachOctant(node, [&](int begin, int end) {
                nodes[child] = {};
                nodes[child].begin = begin;
                nodes[child].end = end;
                child++;
            });
        }
        levels.push_back(firstChild[count]);
    }
}

void Octree::computeMoments(Node &node) const {
    // Calls action(point) for each part of the node: its particles if it is a leaf, otherwise
    // its children. A particle is a node with no size.
    const auto forEachPart = [&](const auto &action) {
        if (node.isLeaf()) {
            for (int i = node.begin; i < node.end; i++) {
                Node point{};
                point.centerOfMass = point.low = point.high = {bodies.x[i], bodies.y[i], bodies.z[i]};
                point.mass = bodies.mass[i];
                action(point);
            }
        } else {
            for (int i = 0; i < node.childCount; i++) action(nodes[node.firstChild + i]);
        }
    };

    node.low = glm::vec3(std::numeric_limits<float>::max());
    node.high = glm::vec3(std::numeric_limits<float>::lowest());
    forEachPart([&](const Node &part) {
        node.low = glm::min(node.low, part.low);
        node.high = glm::max(node.high, part.high);
        node.mass += part.mass;
    });

    // Relative to the center of the box: absolute positions would lose precision
    const glm::vec3 center = (node.low + node.high) * 0.5f;
    glm::vec3 weighted(0.f);
    forEachPart([&](const Node &part) { weighted += (part.centerOfMass - center) * part.mass; });
    const glm::vec3 offset = node.mass > 0.f ? weighted / node.mass : glm::vec3(0.f);
    node.centerOfMass = center + offset;

    forEachPart([&](const Node &part) {
        const glm::vec3 d = part.centerOfMass - node.centerOfMass;
        node.xx += part.xx + part.mass * d.x * d.x;
        node.yy += part.yy + part.mass * d.y * d.y;
        node.zz += part.zz + part.mass * d.z * d.z;
        node.xy += part.xy + part.mass * d.x * d.y;
        node.xz += part.xz + part.mass * d.x * d.z;
        node.yz += part.yz + part.mass * d.y * d.z;
    });

    // The usual criterion is s / d < theta. Adding the distance between the center of mass and
    // the center of the box (Barnes, 1994) avoids large errors when the mass sits in a corner.
    const glm::vec3 size = node.high - node.low;
    const float openDistance = theta > 0.f
        ? std::max({size.x, size.y, size.z}) / theta + glm::length(offset)
        : std::numeric_limits<float>::infinity();
    node.squaredOpenDistance = openDistance * openDistance;
}

// The largest nodes with at most kGroupSize particles, in Morton order within each level
void Octree::findGroups() {
    groups.clear();
    if (nodes[0].size() <= kGroupSize || nodes[0].isLeaf()) groups.push_back(0);
    for (const Node &node : nodes) {
        if (node.size() <= kGroupSize) continue;
        for (int child = node.firstChild; child < node.firstChild + node.childCount; child++) {
            // A leaf can be larger if many particles share the same position
            if (nodes[child].size() <= kGroupSize || nodes[child].isLeaf()) groups.push_back(child);
        }
    }
}

/**
 * Collects what acts on a group. A node is approximated only if it is far enough from every
 * point of the group's box, so the lists are valid for all of its particles.
 */
void Octree::walk(const Node &group, InteractionLists &lists) const {
    lists.clear();
    lists.stack.assign(1, 0);

    while (!lists.stack.empty()) {
        const Node &node = nodes[lists.stack.back()];
        lists.stack.pop_back();

        const glm::vec3 closest = glm::clamp(node.centerOfMass, group.low, group.high);
        const glm::vec3 offset = node.centerOfMass - closest;
        const bool isFar = glm::dot(offset, offset) > node.squaredOpenDistance;

        if (isFar && node.size() >= kMinApproximated) {
            if (quadrupoles) lists.addCell(node);
            else lists.bodies.append(node.centerOfMass, node.mass);
        } else if (node.isLeaf()) {
            lists.bodies.append(bodies, node.begin, node.end);
        } else {
            for (int i = 0; i < node.childCount; i++) lists.stack.push_back(node.firstChild + i);
        }
    }
}

void Octree::computeForces(ParticleSystem &particles, float squaredSoftening) const {
    const int groupCount = static_cast<int>(groups.size());

    #pragma omp parallel num_threads(threads)
    {
        InteractionLists lists;

        // Dynamic because groups in dense regions interact with many more nodes
        #pragma omp for schedule(dynamic, 8)
        for (int g = 0; g < groupCount; g++) {
            const Node &group = nodes[groups[g]];
            walk(group, lists);
            for (int i = group.begin; i < group.end; i++) {
                const glm::vec3 position(bodies.x[i], bodies.y[i], bodies.z[i]);
                particles.getForces()[i] = glm::vec4(
                    gravity(lists.bodies, position, squaredSoftening) + lists.cellGravity(position, squaredSoftening), 0.f);
            }
        }
    }
}
