#ifndef N_BODY_ARGUMENTSPARSER_H
#define N_BODY_ARGUMENTSPARSER_H

#include <cstddef>
#include <string>
#include "enums.h"

// Parses the command line. Prints the usage and exits on -h or on invalid arguments.
class ArgumentsParser {
public:
    ArgumentsParser(int argc, char *argv[]);

    Version getVersion() const { return version; }
    InitializationType getInitializationType() const { return init; }
    size_t getNumParticles() const { return numParticles; }
    float getTimeStep() const { return timeStep; }
    float getSquaredSoftening() const { return squaredSoftening; }
    unsigned int getSeed() const { return seed; }
    const std::string &getFilePath() const { return filePath; }

private:
    Version version = Version::PP_CPU_SEQUENTIAL;
    InitializationType init = InitializationType::GALAXY;
    size_t numParticles = 100;
    float timeStep = 0.001f;
    float squaredSoftening = 0.0935f;
    unsigned int seed;  // random unless -seed is given
    std::string filePath;
};

#endif //N_BODY_ARGUMENTSPARSER_H
