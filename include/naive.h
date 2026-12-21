#pragma once

#include "particle.h"
#include "vector3.h"

#include <vector>

namespace nbody {

Vector3 compute_acceleration_naive(const std::vector<Particle>& p,
                                   std::size_t i,
                                   double G = 6.67430e-11,
                                   double softening = 0.0);

void compute_all_acceleration_naive(std::vector<Vector3>& accelerations,
                                    const std::vector<Particle>& p,
                                    double G = 6.67430e-11,
                                    double softening = 0.0);

} // nbody namespace
