#pragma once

#include "particle.h"

#include <cstddef>
#include <vector>

namespace nbody {

class OctreeV1 {
public:
    OctreeV1(const std::vector<Particle>& particles);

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

    void compute_all_accelerationsSIMD(std::vector<Vector3>& accelerations,
                                       double theta = 0.5,
                                       double G = 6.67430e-11,
                                       double softening = 0.0);

private:
    static constexpr size_t LEAF_CAPACITY = 8;

    struct Node {
        Vector3 bbox_min;
        Vector3 bbox_max;
        double total_mass = 0.0;
        Vector3 center_of_mass;
        std::vector<int> children{std::vector<int>(8, -1)};
        std::vector<size_t> leaf_particles{std::vector<size_t>(LEAF_CAPACITY)};
        size_t leaf_count = 0;
        bool is_leaf = true;
    };

    const std::vector<Particle>* particles_ = nullptr;
    std::vector<Node> nodes_;
    size_t root_ = 0;

    int build_node(const std::vector<size_t>& indices,
                   const Vector3& bbox_min,
                   const Vector3& bbox_max,
                   int depth);

    void compute_mass_and_com();

    void acceleration_iterative(size_t target,
                                double theta,
                                double G,
                                double epsilon,
                                Vector3& acceleration) const;

    #ifdef NBODY_HAVE_SIMD
    void acceleration_iterative_simd(size_t target,
                                     int node_idx,
                                     double theta,
                                     double G,
                                     double epsilon,
                                     Vector3& acceleration);
    #endif

};

} // nbody namespace
