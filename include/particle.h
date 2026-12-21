#pragma once

#include "vector3.h"

namespace nbody {

struct Particle {
    Vector3 position;
    Vector3 velocity;
    Vector3 acceleration;
    
    double mass = 1.0;
};

} // nbody namespace