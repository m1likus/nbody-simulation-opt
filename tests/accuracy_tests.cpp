#include "tests_utility.h"
#include "naive.h"
#include "octree.h"
#include "octreeV1.h"

#include <gtest/gtest.h>

using namespace nbody;
using namespace ::testing;
using namespace test_utility;

namespace {

auto testing_values = ::testing::Values(
    "two_body",
    "collinear_3",
    "near_collision",
    "plane_z0",
    "line_x",
    "uniform_100",
    "uniform_1000",
    "uniform_10000",
    "plummer_100",
    "plummer_1000",
    "plummer_10000",
    "two_clusters",
    "hierarchical_8"
);

//---------------------------------------------------------------------------------

class NaiveVsRebound : public TestWithParam<std::string> {};

TEST_P(NaiveVsRebound, MatchesRebound) {
    auto param = GetParam();
    auto test_case = read_test_case(test_data_path("ref_" + param + ".csv"));
    std::vector<Vector3> computed(test_case.particles.size());
    compute_all_acceleration_naive(computed, test_case.particles, G_NEWTON);

    double tol = 1e-11;
    double error = max_rel_error(test_case.particles, test_case.references, computed);
    EXPECT_LT(error, tol);
}

INSTANTIATE_TEST_SUITE_P(AllConfigs, NaiveVsRebound, testing_values);

//---------------------------------------------------------------------------------

TEST(OctreeAccuracy, ThetaZeroMatchesNaive) {
    auto test_case = read_test_case(test_data_path("ref_plummer_1000.csv"));
    Octree tree(test_case.particles);

    for (size_t i = 0; i < test_case.particles.size(); ++i) {
        Vector3 a_naive = compute_acceleration_naive(test_case.particles, i, G_NEWTON);
        Vector3 a_bh = tree.compute_acceleration(i, 0.0, G_NEWTON);
        EXPECT_NEAR(a_bh.x, a_naive.x, 1e-11);
        EXPECT_NEAR(a_bh.y, a_naive.y, 1e-11);
        EXPECT_NEAR(a_bh.z, a_naive.z, 1e-11);
    }
}

TEST(OctreeAccuracy, ErrorDecreasesWithTheta) {
    auto test_case = read_test_case(test_data_path("ref_plummer_1000.csv"));
    Octree tree(test_case.particles);

    double prev_err = 1e9;
    for (double theta : {1.0, 0.5, 0.25, 0.1}) {
        std::vector<Vector3> computed(test_case.particles.size());
        tree.compute_all_accelerations(computed, theta, G_NEWTON);

        double err = max_rel_error(test_case.particles, test_case.references, computed);
        EXPECT_LT(err, prev_err);
        prev_err = err;
    }
}

TEST(OctreeAccuracy, DegenerateLineDistribution) {
    auto test_case = read_test_case(test_data_path("ref_line_x.csv"));
    Octree tree(test_case.particles);
    for (std::size_t i = 0; i < test_case.particles.size(); ++i) {
        Vector3 a = tree.compute_acceleration(i, 0.5, G_NEWTON);
        EXPECT_FALSE(std::isnan(a.x));
        EXPECT_FALSE(std::isnan(a.y));
        EXPECT_FALSE(std::isnan(a.z));
    }
}

TEST(OctreeAccuracy, DegeneratePlaneDistribution) {
    auto test_case = read_test_case(test_data_path("ref_plane_z0.csv"));
    Octree tree(test_case.particles);
    for (std::size_t i = 0; i < test_case.particles.size(); ++i) {
        Vector3 a = tree.compute_acceleration(i, 0.5, G_NEWTON);
        EXPECT_FALSE(std::isnan(a.x));
        EXPECT_FALSE(std::isnan(a.y));
        EXPECT_FALSE(std::isnan(a.z));
    }
}

class OctreeVsRebound : public TestWithParam<std::string> {};

TEST_P(OctreeVsRebound, MatchesRebound) {
    auto param = GetParam();
    auto test_case = read_test_case(test_data_path("ref_" + param + ".csv"));
    Octree tree(test_case.particles);

    std::vector<Vector3> computed(test_case.particles.size());
    tree.compute_all_accelerations(computed, 0.1, G_NEWTON);

    double tol = (param == "plane_z0" || param == "line_x") ? 1e-2 : 1e-3;
    double error = max_rel_error(test_case.particles, test_case.references, computed);
    EXPECT_LT(error, tol);
}

INSTANTIATE_TEST_SUITE_P(AllConfigs, OctreeVsRebound, testing_values);

//---------------------------------------------------------------------------------

TEST(OctreeV1Accuracy, ThetaZeroMatchesNaive) {
    auto test_case = read_test_case(test_data_path("ref_plummer_1000.csv"));
    OctreeV1 tree(test_case.particles);

    for (size_t i = 0; i < test_case.particles.size(); ++i) {
        Vector3 a_naive = compute_acceleration_naive(test_case.particles, i, G_NEWTON);
        Vector3 a_bh = tree.compute_acceleration(i, 0.0, G_NEWTON);
        EXPECT_NEAR(a_bh.x, a_naive.x, 1e-12);
        EXPECT_NEAR(a_bh.y, a_naive.y, 1e-12);
        EXPECT_NEAR(a_bh.z, a_naive.z, 1e-12);
    }
}

TEST(OctreeV1Accuracy, ErrorDecreasesWithTheta) {
    auto test_case = read_test_case(test_data_path("ref_plummer_1000.csv"));
    OctreeV1 tree(test_case.particles);

    double prev_err = 1e9;
    for (double theta : {1.0, 0.5, 0.25, 0.1}) {
        std::vector<Vector3> computed(test_case.particles.size());
        tree.compute_all_accelerations(computed, theta, G_NEWTON);

        double err = max_rel_error(test_case.particles, test_case.references, computed);
        EXPECT_LT(err, prev_err);
        prev_err = err;
    }
}

TEST(OctreeV1Accuracy, DegenerateLineDistribution) {
    auto test_case = read_test_case(test_data_path("ref_line_x.csv"));
    OctreeV1 tree(test_case.particles);
    for (std::size_t i = 0; i < test_case.particles.size(); ++i) {
        Vector3 a = tree.compute_acceleration(i, 0.5, G_NEWTON);
        EXPECT_FALSE(std::isnan(a.x));
        EXPECT_FALSE(std::isnan(a.y));
        EXPECT_FALSE(std::isnan(a.z));
    }
}

TEST(OctreeV1Accuracy, DegeneratePlaneDistribution) {
    auto test_case = read_test_case(test_data_path("ref_plane_z0.csv"));
    OctreeV1 tree(test_case.particles);
    for (std::size_t i = 0; i < test_case.particles.size(); ++i) {
        Vector3 a = tree.compute_acceleration(i, 0.5, G_NEWTON);
        EXPECT_FALSE(std::isnan(a.x));
        EXPECT_FALSE(std::isnan(a.y));
        EXPECT_FALSE(std::isnan(a.z));
    }
}

class OctreeV1VsRebound : public TestWithParam<std::string> {};

TEST_P(OctreeV1VsRebound, MatchesRebound) {
    auto param = GetParam();
    auto test_case = read_test_case(test_data_path("ref_" + param + ".csv"));
    OctreeV1 tree(test_case.particles);

    std::vector<Vector3> computed(test_case.particles.size());
    tree.compute_all_accelerations(computed, 0.1, G_NEWTON);

    double tol = (param == "plummer_1000" || param == "plummer_10000") ? 3e-4 : 1e-4;
    double error = max_rel_error(test_case.particles, test_case.references, computed);
    EXPECT_LT(error, tol);
}

INSTANTIATE_TEST_SUITE_P(AllConfigs, OctreeV1VsRebound, testing_values);

//---------------------------------------------------------------------------------
#ifdef NBODY_HAVE_OPENMP

class OctreeOMPVsRebound : public TestWithParam<std::string> {};

TEST_P(OctreeOMPVsRebound, MatchesRebound) {
    auto param = GetParam();
    auto test_case = read_test_case(test_data_path("ref_" + param + ".csv"));
    Octree tree(test_case.particles);

    std::vector<Vector3> computed(test_case.particles.size());
    tree.compute_all_accelerationsOMP(computed, 0.1, G_NEWTON);

    double tol = (param == "plane_z0" || param == "line_x") ? 1e-2 : 1e-3;
    double error = max_rel_error(test_case.particles, test_case.references, computed);
    EXPECT_LT(error, tol);
}

INSTANTIATE_TEST_SUITE_P(AllConfigs, OctreeOMPVsRebound, testing_values);

//---------------------------------------------------------------------------------

class OctreeV1OMPVsRebound : public TestWithParam<std::string> {};

TEST_P(OctreeV1OMPVsRebound, MatchesRebound) {
    auto param = GetParam();
    auto test_case = read_test_case(test_data_path("ref_" + param + ".csv"));
    OctreeV1 tree(test_case.particles);

    std::vector<Vector3> computed(test_case.particles.size());
    tree.compute_all_accelerationsOMP(computed, 0.1, G_NEWTON);

    double tol = (param == "plummer_1000" || param == "plummer_10000") ? 3e-4 : 1e-4;
    double error = max_rel_error(test_case.particles, test_case.references, computed);
    EXPECT_LT(error, tol);
}

INSTANTIATE_TEST_SUITE_P(AllConfigs, OctreeV1OMPVsRebound, testing_values);

#ifdef NBODY_HAVE_SIMD

class OctreeV1SIMDVsRebound : public TestWithParam<std::string> {};

TEST_P(OctreeV1SIMDVsRebound, MatchesRebound) {
    auto param = GetParam();
    auto test_case = read_test_case(test_data_path("ref_" + param + ".csv"));
    OctreeV1 tree(test_case.particles);

    std::vector<Vector3> computed(test_case.particles.size());
    tree.compute_all_accelerationsSIMD(computed, 0.1, G_NEWTON);

    double tol = (param == "plummer_1000" || param == "plummer_10000") ? 3e-4 : 1e-4;
    double error = max_rel_error(test_case.particles, test_case.references, computed);
    EXPECT_LT(error, tol);
}

INSTANTIATE_TEST_SUITE_P(AllConfigs, OctreeV1SIMDVsRebound, testing_values);

#endif

#endif

//---------------------------------------------------------------------------------

TEST(OctreeErrorScan, ThetaVsErrorTable) {
    struct Config { const char* name; };
    const std::vector<const char*> configs = {
        "uniform_100", "uniform_1000",
        "plummer_100", "plummer_1000",
        "line_x", "plane_z0"
    };
    const std::vector<double> thetas = {
       1.5, 1.0, 0.5, 0.1, 0.05
    };

    for (const char* cfg : configs) {
        auto test_case = read_test_case(test_data_path(std::string("ref_") + cfg + ".csv"));
        Octree tree(test_case.particles);

        std::printf("\n=== %s ===\n", cfg);
        std::printf("%8s %16s\n", "theta", "max_rel_error");
        std::printf("%s\n", std::string(26, '-').c_str());

        for (double theta : thetas) {
            std::vector<Vector3> computed(test_case.particles.size());
            tree.compute_all_accelerations(computed, theta, G_NEWTON);

            double err = max_rel_error(test_case.particles, test_case.references, computed);
            std::printf("%8.2f %16.6e\n", theta, err);
        }
    }
}

TEST(OctreeV1ErrorScan, ThetaVsErrorTable) {
    struct Config { const char* name; };
    const std::vector<const char*> configs = {
        "uniform_100", "uniform_1000",
        "plummer_100", "plummer_1000",
        "line_x", "plane_z0"
    };
    const std::vector<double> thetas = {
       1.5, 1.0, 0.5, 0.1, 0.05
    };

    for (const char* cfg : configs) {
        auto test_case = read_test_case(test_data_path(std::string("ref_") + cfg + ".csv"));
        OctreeV1 tree(test_case.particles);

        std::printf("\n=== %s ===\n", cfg);
        std::printf("%8s %16s\n", "theta", "max_rel_error");
        std::printf("%s\n", std::string(26, '-').c_str());

        for (double theta : thetas) {
            std::vector<Vector3> computed(test_case.particles.size());
            tree.compute_all_accelerations(computed, theta, G_NEWTON);

            double err = max_rel_error(test_case.particles, test_case.references, computed);
            std::printf("%8.2f %16.6e\n", theta, err);
        }
    }
}

} // anonymous namespace
