#pragma once

#include "particle.h"

#include <cstddef>
#include <functional>
#include <vector>

namespace nbody {

class Octree {
public:
    Octree(const std::vector<Particle>& particles);

    Vector3 compute_acceleration(size_t i,
                                 double theta = 0.5,
                                 double G = 6.67430e-11,
                                 double softening = 0.0) const;

    void compute_all_accelerations(std::vector<Vector3>& accelerations,
                                   double theta = 0.5,
                                   double G = 6.67430e-11,
                                   double softening = 0.0);

    void compute_all_accelerationsOMP(std::vector<Vector3>& accelerations,
                                   double theta = 0.5,
                                   double G = 6.67430e-11,
                                   double softening = 0.0);
private:

    struct Node {
        Vector3 center;
        double half_size = 0.0;
        double total_mass = 0.0;
        Vector3 center_of_mass;
        std::vector<int> children{std::vector<int>(8, -1)};
        size_t particle_idx = (size_t)-1;
        bool is_leaf = true;
    };

    const std::vector<Particle>* particles_ = nullptr;
    std::vector<Node> nodes_;
    size_t root_ = 0;

    int build_node(const std::vector<size_t>& indices,
                   const Vector3& center,
                   double half_size,
                   int depth);

    void compute_mass_and_com();

    void acceleration_recursive(size_t target,
                                int node_idx,
                                double theta,
                                double G,
                                double epsilon,
                                Vector3& acceleration) const;
};

} // nbody namespace
