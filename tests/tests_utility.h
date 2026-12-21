#pragma once

#include "particle.h"

#include <fstream>
#include <string>
#include <sstream>
#include <vector>

#ifndef TEST_DATA_DIR
#error "TEST_DATA_DIR must be defined by CMake"
#endif

namespace test_utility {

struct RefAcceleration {
    double ax, ay, az;
};

struct TestCase {
    std::vector<nbody::Particle> particles;
    std::vector<RefAcceleration> references;
};

inline std::string test_data_path(const std::string& file) {
    return std::string(TEST_DATA_DIR) + "/" + file;
}

inline TestCase read_test_case(const std::string& path) {
    TestCase tc;
    std::ifstream f(path);
    if (!f.good()) {
        throw std::runtime_error("cannot open " + path);
    }
    std::string line;
    std::getline(f, line); // get header
    while(std::getline(f, line)) {
        std::stringstream ss(line);
        std::string token;
        nbody::Particle particle;
        RefAcceleration reference;
        std::getline(ss, token, ',');
        std::getline(ss, token, ',');
        particle.position.x = std::stod(token);
        std::getline(ss, token, ',');
        particle.position.y = std::stod(token);
        std::getline(ss, token, ',');
        particle.position.z = std::stod(token);
        std::getline(ss, token, ',');
        particle.mass = std::stod(token);
        std::getline(ss, token, ',');
        reference.ax = std::stod(token);
        std::getline(ss, token, ',');
        reference.ay = std::stod(token);
        std::getline(ss, token, ',');
        reference.az = std::stod(token);
        tc.particles.push_back(particle);
        tc.references.push_back(reference);
    }
    return tc;
}

inline double max_rel_error(const std::vector<nbody::Particle>& ps,
                            const std::vector<RefAcceleration>& refs,
                            const std::vector<nbody::Vector3>& computed) {
    double max_error = 0.0;
    for (size_t i = 0; i < ps.size(); ++i) {
        double dx = computed[i].x - refs[i].ax;
        double dy = computed[i].y - refs[i].ay;
        double dz = computed[i].z - refs[i].az;
        double error = std::sqrt(dx * dx + dy * dy + dz * dz);
        double ref = std::sqrt(refs[i].ax * refs[i].ax +
                               refs[i].ay * refs[i].ay +
                               refs[i].az * refs[i].az);
        max_error = std::max(max_error, error / (ref + 1e-30));
    }
    return max_error;
}

inline constexpr double G_NEWTON = 6.67430e-11;

} // test_utility namespace
