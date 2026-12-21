#include "octree.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <iostream>

#ifdef NBODY_HAVE_SIMD
#include <immintrin.h>
#endif

namespace nbody {

namespace{

constexpr int MAX_DEPTH = 20;
constexpr size_t LEAF_CAPACITY = 1;

int octant(const Vector3& p, const Vector3& center) {
    int idx = 0;
    if (p.x >= center.x) {
        idx |= 1;
    }
    if (p.y >= center.y) {
        idx |= 2;
    }
    if (p.z >= center.z) {
        idx |= 4;
    }
    return idx;
}

Vector3 child_center(const Vector3& parent_center, double half_size, int oct) {
    double offset = half_size * 0.5;
    return {
        parent_center.x + ((oct & 1) ? offset : -offset),
        parent_center.y + ((oct & 2) ? offset : -offset),
        parent_center.z + ((oct & 4) ? offset : -offset),
    };
}

} // anonymous namespace

Octree::Octree(const std::vector<Particle>& particles) : particles_(&particles) {
    if (particles.empty()) {
        throw std::runtime_error("Empty particle set");
    }

    Vector3 low  = particles[0].position;
    Vector3 high = particles[0].position;
    for (const auto& p : particles) {
        low.x  = std::min(low.x,  p.position.x);
        high.x = std::max(high.x, p.position.x);

        low.y  = std::min(low.y,  p.position.y);
        high.y = std::max(high.y, p.position.y);

        low.z  = std::min(low.z,  p.position.z);
        high.z = std::max(high.z, p.position.z);
    }

    Vector3 center = (low + high) * 0.5;
    double half = std::max({high.x - low.x,
                            high.y - low.y,
                            high.z - low.z}) * 0.5;
    if (half <= 0.0) {
        half = 1.0;
    }

    std::vector<size_t> indices(particles.size());
    for (size_t i = 0; i < indices.size(); ++i) {
        indices[i] = i;
    }

    root_ = build_node(indices, center, half, 0);
    compute_mass_and_com();
}

int Octree::build_node(const std::vector<size_t>& indices,
                      const Vector3& center,
                      double half_size,
                      int depth) {
    int idx = (int)(nodes_.size());
    nodes_.push_back(Node{});
    nodes_[idx].center = center;
    nodes_[idx].half_size = half_size;

    if (indices.size() <= LEAF_CAPACITY || depth >= MAX_DEPTH) {
        nodes_[idx].is_leaf = true;
        nodes_[idx].particle_idx = indices[0];
        return idx;
    }

    nodes_[idx].is_leaf = false;
    std::vector<std::vector<size_t>> buckets(8);
    for (size_t pi : indices) {
        buckets[octant((*particles_)[pi].position, center)].push_back(pi);
    }
    for (int i = 0; i < 8; ++i) {
        if (buckets[i].empty()) {
            continue;
        }
        Vector3 cc = child_center(center, half_size, i);
        int child = build_node(buckets[i], cc, half_size * 0.5, depth + 1);
        nodes_[idx].children[i] = child;
    }
    return idx;
}

void Octree::compute_mass_and_com() {
    std::function<void(int)> dfs = [&](int idx) {
        Node& n = nodes_[idx];
        if (n.is_leaf) {
            const Particle& p = (*particles_)[n.particle_idx];
            n.total_mass = p.mass;
            n.center_of_mass = p.position;
            return;
        }
        double m = 0.0;
        Vector3 com{};
        for (int c : n.children) {
            if (c < 0) {
                continue;
            }
            dfs(c);
            m += nodes_[c].total_mass;
            com += nodes_[c].center_of_mass * nodes_[c].total_mass;
        }
        n.total_mass = m;
        n.center_of_mass = (m > 0.0) ? com * (1.0 / m) : n.center;
    };
    dfs((int)(root_));
}

Vector3 Octree::compute_acceleration(size_t i,
                                     double theta,
                                     double G,
                                     double softening) const {
    Vector3 acceleration{};
    double epsilon = softening * softening;
    acceleration_recursive(i, (int)root_, theta, G, epsilon, acceleration);
    return acceleration;
}

void Octree::acceleration_recursive(size_t target,
                                    int node_idx,
                                    double theta,
                                    double G,
                                    double epsilon,
                                    Vector3& acceleration) const {
    const Node& n = nodes_[node_idx];
    if (n.total_mass == 0.0) {
        return;
    }

    const Vector3& p = (*particles_)[target].position;
    Vector3 diff = n.center_of_mass - p;
    double r2 = diff.norm2() + epsilon;
    double r = std::sqrt(r2);

    if (n.is_leaf) {
        if (n.particle_idx == target) {
            return;
        }
        double inv_r3 = 1.0 / (r2 * r);
        acceleration += diff * (G * n.total_mass * inv_r3);
    } else if ((2.0 * n.half_size) / r < theta) {
        double inv_r3 = 1.0 / (r2 * r);
        acceleration += diff * (G * n.total_mass * inv_r3);
    } else {
        for (int c : n.children) {
            if (c >= 0) {
                acceleration_recursive(target, c, theta, G, epsilon, acceleration);
            }
        }
    }
}

void Octree::compute_all_accelerations(std::vector<Vector3>& accelerations,
                                       double theta,
                                       double G,
                                       double softening) {
    double epsilon = softening * softening;

    for (size_t i = 0; i < accelerations.size(); ++i) {
        acceleration_recursive(i, (int)root_, theta, G, epsilon, accelerations[i]);
    }
}

void Octree::compute_all_accelerationsOMP(std::vector<Vector3>& accelerations,
                                          double theta,
                                          double G,
                                          double softening) {
    double epsilon = softening * softening;

    #ifdef NBODY_HAVE_OPENMP
    #pragma omp parallel for schedule(dynamic, 16)
    #endif
    for (size_t i = 0; i < accelerations.size(); ++i) {
        acceleration_recursive(i, (int)root_, theta, G, epsilon, accelerations[i]);
    }
}

} // nbody namespace

