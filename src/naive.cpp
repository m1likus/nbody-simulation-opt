#include "naive.h"

namespace nbody {

Vector3 compute_acceleration_naive(const std::vector<Particle>& p,
                                   std::size_t i,
                                   double G,
                                   double softening) {
    Vector3 a{};
    const Vector3& pi = p[i].position;
    const double epsilon = softening * softening;

    for (size_t j = 0; j < p.size(); ++j) {
        if (j == i) continue;
        Vector3 diff = p[j].position - pi;
        double r2 = diff.norm2() + epsilon;
        double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
        a += diff * (G * p[j].mass * inv_r3);
    }
    return a;
}

void compute_all_acceleration_naive(std::vector<Vector3>& accelerations,
                                    const std::vector<Particle>& p,
                                    double G ,
                                    double softening) {
    for (size_t i = 0; i < accelerations.size(); ++i) {
       accelerations[i] = compute_acceleration_naive(p, i, G, softening);
    }
}

} // nbody namespace
