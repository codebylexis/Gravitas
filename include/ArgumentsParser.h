#ifndef N_BODY_ARGUMENTSPARSER_H
#define N_BODY_ARGUMENTSPARSER_H

#include <cstddef>
#include <string>
#include "Factory.h"

// Parses the command line. Prints the usage and exits on -h or on invalid arguments.
class ArgumentsParser {
public:
    ArgumentsParser(int argc, char *argv[]);

    Version getVersion() const { return version; }
    InitializationType getInitializationType() const { return init; }
    size_t getNumParticles() const { return numParticles; }
    float getTimeStep() const { return timeStep; }
    float getSquaredSoftening() const { return squaredSoftening; }
    std::optional<float> getTheta() const { return theta; }
    unsigned int getSeed() const { return seed; }
    const std::string &getFilePath() const { return filePath; }

private:
    Version version = Version::BARNES_HUT_CPU_PARALLEL;
    InitializationType init = InitializationType::GALAXY;
    size_t numParticles = 20000;
    float timeStep = 0.001f;
    float squaredSoftening = 0.f;  // replaced by the default for the initial configuration
    std::optional<float> theta;
    unsigned int seed;  // random unless -seed is given
    std::string filePath;
};

#endif //N_BODY_ARGUMENTSPARSER_H
