#ifndef N_BODY_PARTICLESYSTEMFILE_H
#define N_BODY_PARTICLESYSTEMFILE_H

#include <string>
#include "ParticleSystemInitializer.h"

// Particles read from a text file. The format is described in README.md.
class ParticleSystemFile : public ParticleSystemInitializer {
public:
    explicit ParticleSystemFile(std::string filePath);
    std::unique_ptr<ParticleSystem> generateParticles(glm::vec3 worldDimensions) override;

private:
    std::string path;
};

#endif //N_BODY_PARTICLESYSTEMFILE_H
