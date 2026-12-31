#include "ArgumentsParser.h"
#include "Galaxy.h"
#include <cstdlib>
#include <iostream>
#include <random>

namespace {
    const char *const USAGE = R"(Usage: N-body [options]

  -v, -version N     Solver (default 6)
                       1  Brute force, CPU sequential
                       2  Brute force, CPU parallel
                       3  Brute force, GPU
                       4  Brute force, GPU with shared-memory tiles
                       5  Barnes-Hut, CPU sequential
                       6  Barnes-Hut, CPU parallel
                       7  Barnes-Hut, GPU
                       8  Fast multipole method, CPU parallel (in progress)
  -n N               Number of particles (default 20000)
  -i, -init N        Initial configuration (default 2)
                       1  Cube            4  Sphere surface
                       2  Galaxy disk     5  Ball
                       3  Three bodies    6  Cube surface
                       7  Colliding galaxies
  -t, -time-step X   Time step (default 0.001)
  -s, -softening X   Squared Plummer softening (default 0.0025 for the
                     galaxies, 0.0935 for everything else)
  -theta X           Opening angle of solvers 5 to 8 (default 0.5, or 0.4
                     for solver 8). Smaller is more accurate and slower
  -seed N            Random seed, to repeat a previous run (default: random)
  -f, -file PATH     Load the particles from a file (overrides -n and -i)
  -h, -help          Show this help

The GPU solvers need OpenGL 4.3, which macOS does not support.
)";

    [[noreturn]] void fail(const std::string &message) {
        std::cerr << "Error: " << message << "\n\n" << USAGE;
        std::exit(EXIT_FAILURE);
    }

    // Parses the whole string as a number in [min, max]
    double parseNumber(const std::string &option, const std::string &text, double min, double max) {
        try {
            size_t used = 0;
            const double value = std::stod(text, &used);
            if (used == text.size() && value >= min && value <= max) return value;
        } catch (const std::exception &) {
            // Not a number; reported below
        }
        fail("invalid value for " + option + ": " + text);
    }

    long long parseInteger(const std::string &option, const std::string &text, double min, double max) {
        const double value = parseNumber(option, text, min, max);
        const long long integer = static_cast<long long>(value);
        if (static_cast<double>(integer) != value) fail(option + " must be a whole number: " + text);
        return integer;
    }
}

ArgumentsParser::ArgumentsParser(int argc, char *argv[]) : seed(std::random_device{}()) {
    for (int i = 1; i < argc; i++) {
        const std::string option = argv[i];
        if (option == "-h" || option == "-help" || option == "--help") {
            std::cout << USAGE;
            std::exit(EXIT_SUCCESS);
        }

        const auto next = [&]() -> std::string {
            if (i + 1 >= argc) fail("missing value for " + option);
            return argv[++i];
        };

        if (option == "-v" || option == "-version") {
            version = static_cast<Version>(parseInteger(option, next(), PP_CPU_SEQUENTIAL, FAST_MULTIPOLE_CPU));
        } else if (option == "-n") {
            numParticles = static_cast<size_t>(parseInteger(option, next(), 1, 100e6));
        } else if (option == "-i" || option == "-init") {
            init = static_cast<InitializationType>(parseInteger(option, next(), CUBE, COLLISION));
        } else if (option == "-t" || option == "-time-step") {
            timeStep = static_cast<float>(parseNumber(option, next(), 1e-9, 1e3));
        } else if (option == "-s" || option == "-softening") {
            squaredSoftening = static_cast<float>(parseNumber(option, next(), 1e-9, 1e6));
        } else if (option == "-theta") {
            theta = static_cast<float>(parseNumber(option, next(), 0.0, 1.0));
        } else if (option == "-seed") {
            seed = static_cast<unsigned int>(parseInteger(option, next(), 0, 4294967295.0));
        } else if (option == "-f" || option == "-file") {
            filePath = next();
        } else {
            fail("unknown option " + option);
        }
    }
    if (!filePath.empty()) init = SYSTEM_FILE;
    if (squaredSoftening == 0.f) {
        squaredSoftening = init == GALAXY || init == COLLISION ? GALAXY_SQUARED_SOFTENING : 0.0935f;
    }
}
