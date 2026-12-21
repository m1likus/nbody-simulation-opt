#include "tests_utility.h"
#include "naive.h"
#include "octree.h"
#include "octreeV1.h"

#include <cmath>
#include <random>
#include <string>
#include <unordered_map>

#include <benchmark/benchmark.h>

using namespace nbody;
using namespace test_utility;

namespace {

constexpr double PI = 3.141592653589793;

static std::unordered_map<std::string, std::vector<Particle>> cache;

enum class TestType : int {
    UNIFORM = 0,
    PLUMMER = 1
};

std::string to_string(TestType t) {
    switch (t) {
        case TestType::UNIFORM: return "uniform";
        case TestType::PLUMMER: return "plummer";
    }
    return "unknown";
}

static const std::vector<Particle>& get_particles(TestType kind,
                                                  int n,
                                                  unsigned seed = 42) {
    std::string key = to_string(kind) + "_" + std::to_string(n);
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    std::mt19937 rng(seed);
    std::vector<Particle> ps(n);

    if (kind == TestType::UNIFORM) {
        std::uniform_real_distribution<double> pos(-1.0, 1.0);
        std::uniform_real_distribution<double> mass(0.5, 2.0);
        for (auto& p : ps) {
            p.position = {pos(rng), pos(rng), pos(rng)};
            p.mass     = mass(rng);
        }
    } else if (kind == TestType::PLUMMER) {
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::uniform_real_distribution<double> u11(-1.0, 1.0);
        std::uniform_real_distribution<double> u02pi(0.0, 2 * PI);

        for (auto& p : ps) {
            double u = u01(rng);
            double a = 0.5;
            double r = a / std::sqrt(std::pow(u, -2.0 / 3.0) - 1.0);
            double cos_t = u11(rng);
            double sin_t = std::sqrt(1.0 - cos_t * cos_t);
            double phi = u02pi(rng);

            p.position = {r * sin_t * std::cos(phi),
                        r * sin_t * std::sin(phi),
                        r * cos_t};
            p.mass = 1.0 / n;
        }
    } else {
        std::runtime_error("Wrong TestType");
    }

    return cache.emplace(key, std::move(ps)).first->second;
}

static void benchmark_naive(benchmark::State& state) {
    const int n     = state.range(0);
    const auto kind = (TestType)(state.range(1));

    const auto& ps = get_particles(kind, n);

    for (auto _ : state) {
        double total = 0.0;
        for(size_t i = 0; i < ps.size(); ++i) {
            Vector3 a = compute_acceleration_naive(ps, i, G_NEWTON);
            total += a.norm2();
        }
        benchmark::DoNotOptimize(total);
    }
}

static void benchmark_octree(benchmark::State& state) {
    const int n        = state.range(0);
    const auto kind    = (TestType)(state.range(1));
    const double theta = state.range(2) / 100.0;

    const auto& ps = get_particles(kind, n);

    for (auto _ : state) {
        Octree tree(ps);
        double total = 0.0;
        for(size_t i = 0; i < ps.size(); ++i) {
            Vector3 a = tree.compute_acceleration(i, theta, G_NEWTON);
            total += a.norm2();
        }
        benchmark::DoNotOptimize(total);
    }
}

static void benchmark_octreeV1(benchmark::State& state) {
    const int n        = state.range(0);
    const auto kind    = (TestType)(state.range(1));
    const double theta = state.range(2) / 100.0;

    const auto& ps = get_particles(kind, n);

    for (auto _ : state) {
        OctreeV1 tree(ps);
        double total = 0.0;
        for(size_t i = 0; i < ps.size(); ++i) {
            Vector3 a = tree.compute_acceleration(i, theta, G_NEWTON);
            total += a.norm2();
        }
        benchmark::DoNotOptimize(total);
    }
}

#ifdef NBODY_HAVE_OPENMP

static void benchmark_octreeOMP(benchmark::State& state) {
    const int n        = state.range(0);
    const auto kind    = (TestType)(state.range(1));
    const double theta = state.range(2) / 100.0;

    const auto& ps = get_particles(kind, n);
    std::vector<Vector3> computed(ps.size());

    for (auto _ : state) {
        Octree tree(ps);
        double total = 0.0;
        tree.compute_all_accelerationsOMP(computed, theta, G_NEWTON);
        for (const auto& a : computed) {
            total += a.norm2();
        }
        benchmark::DoNotOptimize(total);
    }
}

static void benchmark_octreeV1OMP(benchmark::State& state) {
    const int n        = state.range(0);
    const auto kind    = (TestType)(state.range(1));
    const double theta = state.range(2) / 100.0;

    const auto& ps = get_particles(kind, n);
    std::vector<Vector3> computed(ps.size());

    for (auto _ : state) {
        OctreeV1 tree(ps);
        double total = 0.0;
        tree.compute_all_accelerationsOMP(computed, theta, G_NEWTON);
        for (const auto& a : computed) {
            total += a.norm2();
        }
        benchmark::DoNotOptimize(total);
    }
}


#ifdef NBODY_HAVE_SIMD

static void benchmark_octreeV1SIMD(benchmark::State& state) {
    const int n        = state.range(0);
    const auto kind    = (TestType)(state.range(1));
    const double theta = state.range(2) / 100.0;

    const auto& ps = get_particles(kind, n);
    std::vector<Vector3> computed(ps.size());

    for (auto _ : state) {
        OctreeV1 tree(ps);
        double total = 0.0;
        tree.compute_all_accelerationsSIMD(computed, theta, G_NEWTON);
        for (const auto& a : computed) {
            total += a.norm2();
        }
        benchmark::DoNotOptimize(total);
    }
}


#endif

#endif

#define MAKE_BENCHMARK(FUNC, N, TYPE_NUMBER, TYPE_STRING)                      \
    BENCHMARK(FUNC)                                                            \
    ->Args({N, TYPE_NUMBER})                                                   \
    ->Name(std::string(#FUNC) + "/" + TYPE_STRING + "_" + std::to_string(N))   \
    ->Unit(benchmark::kMillisecond);

MAKE_BENCHMARK(benchmark_naive, 20000,   0, "uniform")
MAKE_BENCHMARK(benchmark_naive, 40000,   0, "uniform")
MAKE_BENCHMARK(benchmark_naive, 60000,   0, "uniform")
MAKE_BENCHMARK(benchmark_naive, 80000,   0, "uniform")
MAKE_BENCHMARK(benchmark_naive, 100000,  0, "uniform")

MAKE_BENCHMARK(benchmark_naive, 20000,   0, "plummer")
MAKE_BENCHMARK(benchmark_naive, 40000,   0, "plummer")
MAKE_BENCHMARK(benchmark_naive, 60000,   0, "plummer")
MAKE_BENCHMARK(benchmark_naive, 80000,   0, "plummer")
MAKE_BENCHMARK(benchmark_naive, 100000,  0, "plummer")

#define MAKE_OCTREE_BENCHMARK(FUNC, N, TYPE_NUMBER, TYPE_STRING, THETA100)   \
    BENCHMARK(FUNC)                                                          \
    ->Args({N, TYPE_NUMBER, THETA100})                                       \
    ->Name(std::string(#FUNC) + "/" + TYPE_STRING + "_" +                    \
           std::to_string(N) + "_theta" + std::to_string(THETA100 / 100.0))  \
    ->Unit(benchmark::kMillisecond);

// octree

MAKE_OCTREE_BENCHMARK(benchmark_octree, 20000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 40000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 60000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 80000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 100000,  0, "uniform", 50)

MAKE_OCTREE_BENCHMARK(benchmark_octree, 20000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 40000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 60000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 80000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 100000,  0, "plummer", 50)

MAKE_OCTREE_BENCHMARK(benchmark_octree, 20000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 40000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 60000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 80000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 100000,  0, "uniform", 100)

MAKE_OCTREE_BENCHMARK(benchmark_octree, 20000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 40000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 60000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 80000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 100000,  0, "plummer", 100)

MAKE_OCTREE_BENCHMARK(benchmark_octree, 20000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 40000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 60000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 80000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 100000,  0, "uniform", 150)

MAKE_OCTREE_BENCHMARK(benchmark_octree, 20000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 40000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 60000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 80000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octree, 100000,  0, "plummer", 150)

// octreeV1

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 20000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 40000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 60000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 80000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 100000,  0, "uniform", 50)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 20000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 40000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 60000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 80000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 100000,  0, "plummer", 50)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 20000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 40000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 60000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 80000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 100000,  0, "uniform", 100)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 20000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 40000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 60000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 80000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 100000,  0, "plummer", 100)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 20000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 40000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 60000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 80000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 100000,  0, "uniform", 150)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 20000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 40000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 60000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 80000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1, 100000,  0, "plummer", 150)


#ifdef NBODY_HAVE_OPENMP

MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 20000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 40000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 60000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 80000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 100000,  0, "uniform", 50)

MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 20000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 40000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 60000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 80000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 100000,  0, "plummer", 50)

MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 20000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 40000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 60000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 80000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 100000,  0, "uniform", 100)

MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 20000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 40000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 60000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 80000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 100000,  0, "plummer", 100)

MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 20000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 40000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 60000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 80000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 100000,  0, "uniform", 150)

MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 20000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 40000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 60000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 80000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeOMP, 100000,  0, "plummer", 150)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 20000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 40000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 60000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 80000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 100000,  0, "uniform", 50)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 20000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 40000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 60000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 80000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 100000,  0, "plummer", 50)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 20000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 40000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 60000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 80000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 100000,  0, "uniform", 100)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 20000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 40000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 60000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 80000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 100000,  0, "plummer", 100)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 20000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 40000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 60000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 80000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 100000,  0, "uniform", 150)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 20000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 40000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 60000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 80000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1OMP, 100000,  0, "plummer", 150)

#ifdef NBODY_HAVE_SIMD

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 20000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 40000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 60000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 80000,   0, "uniform", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 100000,  0, "uniform", 50)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 20000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 40000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 60000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 80000,   0, "plummer", 50)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 100000,  0, "plummer", 50)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 20000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 40000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 60000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 80000,   0, "uniform", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 100000,  0, "uniform", 100)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 20000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 40000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 60000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 80000,   0, "plummer", 100)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 100000,  0, "plummer", 100)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 20000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 40000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 60000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 80000,   0, "uniform", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 100000,  0, "uniform", 150)

MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 20000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 40000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 60000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 80000,   0, "plummer", 150)
MAKE_OCTREE_BENCHMARK(benchmark_octreeV1SIMD, 100000,  0, "plummer", 150)

#endif

#endif

} // anonymous namespace
