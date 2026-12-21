#pragma once

#include <cmath>

namespace nbody {

struct Vector3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Vector3() = default;
    Vector3(double x_, double y_, double z_): x(x_), y(y_), z(z_) {}

    Vector3 operator+(const Vector3& other) const {
        return {x + other.x, y + other.y, z + other.z};
    }

    Vector3 operator-(const Vector3& other) const {
        return {x - other.x, y - other.y, z - other.z};
    }

    Vector3 operator*(double m) const {
        return {x * m, y * m, z * m};
    }

    Vector3& operator+=(const Vector3& other) {
        x += other.x; 
        y += other.y;
        z += other.z;
        return *this;
    }

    double norm2() const {
        return (x * x + y * y + z * z);
    }

    double norm() const {
        return (std::sqrt(norm2()));
    }
};

} // nbody namespace