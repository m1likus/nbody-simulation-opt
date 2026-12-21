#include "octreeV1.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <iostream>

namespace nbody {

namespace{

constexpr int MAX_DEPTH = 20;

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

void child_bbox(const Vector3& low,
                const Vector3& high,
                int oct,
                Vector3& clow,
                Vector3& chigh) {
    Vector3 mid = (low + high) * 0.5;
    clow  = low;
    chigh = high;
    if (oct & 1) {
        clow.x = mid.x;
    } else {
        chigh.x = mid.x;
    }
    if (oct & 2) {
        clow.y = mid.y;
    } else {
        chigh.y = mid.y;
    }
    if (oct & 4) {
        clow.z = mid.z;
    } else {
        chigh.z = mid.z;
    }
}

} // anonymous namespace

OctreeV1::OctreeV1(const std::vector<Particle>& particles) : particles_(&particles) {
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

    double max_extent = std::max({high.x - low.x,
                            high.y - low.y,
                            high.z - low.z});
    if (max_extent <= 0.0) {
        max_extent = 1.0;
    }
    Vector3 center = (low + high) * 0.5;
    Vector3 half{max_extent * 0.5, max_extent * 0.5, max_extent * 0.5};
    low  = center - half;
    high = center + half;

    std::vector<size_t> indices(particles.size());
    for (size_t i = 0; i < indices.size(); ++i) {
        indices[i] = i;
    }

    root_ = build_node(indices, low, high, 0);
    compute_mass_and_com();
}

int OctreeV1::build_node(const std::vector<size_t>& indices,
                         const Vector3& bbox_min,
                         const Vector3& bbox_max,
                         int depth) {
    int idx = (int)(nodes_.size());
    nodes_.push_back(Node{});
    nodes_[idx].bbox_min = bbox_min;
    nodes_[idx].bbox_max = bbox_max;

    if (indices.size() <= LEAF_CAPACITY || depth >= MAX_DEPTH) {
        nodes_[idx].is_leaf = true;
        nodes_[idx].leaf_count = indices.size();
        for (size_t i = 0; i < indices.size(); ++i) {
            nodes_[idx].leaf_particles[i] = indices[i];
        }
        return idx;
    }

    nodes_[idx].is_leaf = false;
    Vector3 mid = (bbox_min + bbox_max) * 0.5;
    std::vector<std::vector<size_t>> buckets(8);
    for (size_t pi : indices) {
        buckets[octant((*particles_)[pi].position, mid)].push_back(pi);
    }
    for (int i = 0; i < 8; ++i) {
        if (buckets[i].empty()) {
            continue;
        }
        Vector3 clow, chigh;
        child_bbox(bbox_min, bbox_max, i, clow, chigh);
        int child = build_node(buckets[i], clow, chigh, depth + 1);
        nodes_[idx].children[i] = child;
    }
    return idx;
}

void OctreeV1::compute_mass_and_com() {
    for(size_t i = nodes_.size(); i-- > 0; ) {
        Node& n = nodes_[i];
        if (n.is_leaf) {
            double m = 0.0;
            Vector3 com{};
            for (size_t j = 0; j < n.leaf_count; ++j) {
                const Particle& p = (*particles_)[n.leaf_particles[j]];
                m += p.mass;
                com += p.position * p.mass;
            }
            n.total_mass = m;
            n.center_of_mass = (m > 0.0) ? com * (1.0 / m) : n.bbox_min;
        } else {
            double m = 0.0;
            Vector3 com{};
            for (int c : n.children) {
                if (c < 0) {
                    continue;
                }
                m += nodes_[c].total_mass;
                com += nodes_[c].center_of_mass * nodes_[c].total_mass;
            }
            n.total_mass = m;
            n.center_of_mass = (m > 0.0) ? com * (1.0 / m) : n.bbox_min;
        }
    }
}

Vector3 OctreeV1::compute_acceleration(size_t i,
                                       double theta,
                                       double G,
                                       double softening) const {
    Vector3 acceleration{};
    double epsilon = softening * softening;
    acceleration_iterative(i, theta, G, epsilon, acceleration);
    return acceleration;
}

void OctreeV1::acceleration_iterative(size_t target,
                                      double theta,
                                      double G,
                                      double epsilon,
                                      Vector3& acceleration) const {
    std::vector<int> stack;
    stack.reserve(64);
    stack.push_back(int(root_));

    const Vector3& p = (*particles_)[target].position;

    while(!stack.empty()){
        int idx = stack.back();
        stack.pop_back();
        const Node& n = nodes_[idx];
        if (n.total_mass == 0.0) {
            continue;
        }

        Vector3 diff = n.center_of_mass - p;
        double r2 = diff.norm2() + epsilon;
        double r = std::sqrt(r2);

        Vector3 extent = n.bbox_max - n.bbox_min;
        double s = std::max(std::max(extent.x, extent.y), extent.z);
        // double s = extent.norm();

        if (n.is_leaf) {
            for (size_t j = 0; j < n.leaf_count; ++j) {
                size_t pi = n.leaf_particles[j];
                if (pi == target) {
                    continue;
                }
                Vector3 ddiff = (*particles_)[pi].position - p;
                double rr2 = ddiff.norm2() + epsilon;
                double rr = std::sqrt(rr2);
                double inv_r3 = 1.0 / (rr2 * rr);
                acceleration += ddiff * (G * (*particles_)[pi].mass * inv_r3);
            }
        } else if ( s / r < theta) {
            double inv_r3 = 1.0 / (r2 * r);
            acceleration += diff * (G * n.total_mass * inv_r3);
        } else {
            for (int c : n.children) {
                if (c >= 0) {
                    stack.push_back(c);
                }
            }
        }
    }
}

void OctreeV1::compute_all_accelerations(std::vector<Vector3>& accelerations,
                                         double theta,
                                         double G,
                                         double softening) {
    double epsilon = softening * softening;

    for (size_t i = 0; i < accelerations.size(); ++i) {
        acceleration_iterative(i, theta, G, epsilon, accelerations[i]);
    }
}

void OctreeV1::compute_all_accelerationsOMP(std::vector<Vector3>& accelerations,
                                          double theta,
                                          double G,
                                          double softening) {
    double epsilon = softening * softening;

    #ifdef NBODY_HAVE_OPENMP
    #pragma omp parallel for schedule(dynamic, 16)
    #endif
    for (size_t i = 0; i < accelerations.size(); ++i) {
        acceleration_iterative(i, theta, G, epsilon, accelerations[i]);
    }
}


void OctreeV1::compute_all_accelerationsSIMD(std::vector<Vector3>& accelerations,
                                               double theta,
                                               double G,
                                               double softening) {
    double epsilon = softening * softening;
    #ifdef NBODY_HAVE_SIMD
    #ifdef NBODY_HAVE_OPENMP
    #pragma omp parallel for schedule(dynamic, 4)
    #endif
    for (size_t i = 0; i < accelerations.size(); ++i) {
        acceleration_iterative_simd(i, (int)(root_), theta, G, epsilon, accelerations[i]);
    }
    #else
    compute_all_accelerations(accelerations, theta, G, softening);
    #endif

}

#ifdef NBODY_HAVE_SIMD
void OctreeV1::acceleration_iterative_simd(size_t target,
                                           int node_idx,
                                           double theta,
                                           double G,
                                           double epsilon,
                                           Vector3& acceleration) {
    std::vector<int> stack;
    stack.reserve(64);
    stack.push_back(node_idx);

    const Vector3& p = (*particles_)[target].position;

    while(!stack.empty()){
        int idx = stack.back();
        stack.pop_back();
        const Node& n = nodes_[idx];
        if (n.total_mass == 0.0) {
            continue;
        }

        Vector3 diff = n.center_of_mass - p;
        double r2 = diff.norm2() + epsilon;
        double r = std::sqrt(r2);

        Vector3 extent = n.bbox_max - n.bbox_min;
        double s = std::max(std::max(extent.x, extent.y), extent.z);
        // double s = extent.norm();

        if (n.is_leaf) {
            double ax = 0.0, ay = 0.0, az = 0.0;

            #pragma omp simd reduction(+:ax,ay,az)
            for (std::size_t j = 0; j < n.leaf_count; ++j) {
                std::size_t pi = n.leaf_particles[j];
                double mask = (pi == target) ? 0.0 : 1.0;

                Vector3 ddif = (*particles_)[pi].position - p;
                double rr2 = ddif.norm2() + epsilon;
                double rr = std::sqrt(rr2);
                double inv_r3 = 1.0 / (rr2 * rr);
                double factor = mask * G * (*particles_)[pi].mass * inv_r3;

                ax += ddif.x * factor;
                ay += ddif.y * factor;
                az += ddif.z * factor;
            }
            acceleration.x += ax;
            acceleration.y += ay;
            acceleration.z += az;
        } else if ( s / r < theta) {
            double inv_r3 = 1.0 / (r2 * r);
            acceleration += diff * (G * n.total_mass * inv_r3);
        } else {
            for (int c : n.children) {
                if (c >= 0) {
                    stack.push_back(c);
                }
            }
        }
    }
}

#endif

} // nbody namespace

