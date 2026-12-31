#include "ParticleSystem.h"

namespace {
    // Bitonic sort only works on inputs whose size is a power of two
    unsigned int nextPowerOfTwo(unsigned int n) {
        unsigned int power = 1;
        while (power < n) power *= 2;
        return power;
    }
}

ParticleSystem::ParticleSystem(const std::vector<Particle> &particles) {
    for (const Particle &p : particles) {
        positions.emplace_back(p.position, static_cast<float>(p.kind));
        velocities.emplace_back(p.velocity, 0.f);
        masses.emplace_back(p.mass, 0.f, 0.f, 0.f);
    }
    forces.resize(particles.size(), glm::vec4(0.f));
}

ParticleSystem::~ParticleSystem() {
    if (vertexArray != 0) {
        glDeleteVertexArrays(1, &vertexArray);
    }
}

void ParticleSystem::reorder(const std::vector<int> &order, int threads) {
    const int n = static_cast<int>(size());
    reordered.resize(n);
    for (auto *attribute : {&positions, &velocities, &masses}) {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < n; i++) {
            reordered[i] = (*attribute)[order[i]];
        }
        attribute->swap(reordered);
    }
}

void ParticleSystem::createBuffers(bool usesGPU) {
    const GLsizeiptr bytes = sizeof(glm::vec4) * size();
    const GLenum usage = usesGPU ? GL_DYNAMIC_COPY : GL_STREAM_DRAW;

    positionsBuffer.create(bytes, positions.data(), usage);
    velocitiesBuffer.create(bytes, velocities.data(), usage);

    // The renderer reads positions and velocities as ordinary vertex attributes, which
    // works on every OpenGL version whether or not compute shaders are available
    glGenVertexArrays(1, &vertexArray);
    glBindVertexArray(vertexArray);
    glBindBuffer(GL_ARRAY_BUFFER, positionsBuffer.getID());
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, velocitiesBuffer.getID());
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);

    if (!usesGPU) return;

    massesBuffer.create(bytes, masses.data(), GL_DYNAMIC_COPY);
    forcesBuffer.create(bytes, forces.data(), GL_DYNAMIC_COPY);
    positionsBuffer.bindBase(0);
    velocitiesBuffer.bindBase(1);
    massesBuffer.bindBase(3);
    forcesBuffer.bindBase(4);
}

void ParticleSystem::upload() {
    const GLsizeiptr bytes = sizeof(glm::vec4) * size();
    positionsBuffer.replaceData(bytes, positions.data(), GL_STREAM_DRAW);
    velocitiesBuffer.replaceData(bytes, velocities.data(), GL_STREAM_DRAW);
}

void ParticleSystem::bindVertexArray() const {
    glBindVertexArray(vertexArray);
}

// Particles that are close in space end up close in memory, so neighbouring threads
// walk similar paths through the octree.
void ParticleSystem::gpuSort() {
    const GLsizeiptr bytes = sizeof(glm::vec4) * size();

    if (!mortonShader) {
        mortonShader = std::make_unique<ComputeShader>("ComputeShaders/morton.glsl");
        bitonicSortShader = std::make_unique<ComputeShader>("ComputeShaders/bitonicSort.glsl");
        rearrangeShader = std::make_unique<ComputeShader>("ComputeShaders/rearrange.glsl");

        paddedNumParticles = nextPowerOfTwo(static_cast<unsigned int>(size()));
        mortonBuffer.create(sizeof(glm::uvec2) * paddedNumParticles, nullptr, GL_DYNAMIC_COPY);
        sortedPositions.create(bytes, nullptr, GL_DYNAMIC_COPY);
        sortedVelocities.create(bytes, nullptr, GL_DYNAMIC_COPY);
        sortedMasses.create(bytes, nullptr, GL_DYNAMIC_COPY);
        mortonBuffer.bindBase(16);
        sortedPositions.bindBase(17);
        sortedVelocities.bindBase(18);
        sortedMasses.bindBase(19);
    }

    // Compute the Morton code of each particle. Padding entries get the largest code.
    mortonShader->use();
    mortonShader->setInt("actualNumParticles", static_cast<int>(size()));
    mortonShader->setInt("paddedNumParticles", static_cast<int>(paddedNumParticles));
    mortonShader->dispatch(paddedNumParticles, 256);

    // Sort the codes. k is the size of the sequences being merged, j the distance
    // between the elements compared in each pass.
    bitonicSortShader->use();
    bitonicSortShader->setInt("numParticles", static_cast<int>(paddedNumParticles));
    for (unsigned int k = 2; k <= paddedNumParticles; k *= 2) {
        bitonicSortShader->setInt("k", static_cast<int>(k));
        for (unsigned int j = k / 2; j > 0; j /= 2) {
            bitonicSortShader->setInt("j", static_cast<int>(j));
            bitonicSortShader->dispatch(paddedNumParticles, 256);
        }
    }

    // Write the particles in sorted order. This can't be done in place, so the result
    // goes to temporary buffers and is copied back.
    rearrangeShader->use();
    rearrangeShader->setInt("numParticles", static_cast<int>(size()));
    rearrangeShader->dispatch(size(), 256);

    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    positionsBuffer.copyFrom(sortedPositions, bytes);
    velocitiesBuffer.copyFrom(sortedVelocities, bytes);
    massesBuffer.copyFrom(sortedMasses, bytes);
}
