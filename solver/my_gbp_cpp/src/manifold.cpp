#include <my_gbp_cpp/gbp.hpp>

#include <Eigen/LU>

#include <cmath>

namespace my_gbp {
namespace {

double sinc(double angle) {
    return angle == 0.0 ? 1.0 : std::sin(angle) / angle;
}

Eigen::Matrix2d translation_map(double theta) {
    const double a = sinc(theta);
    const double half_sinc = sinc(theta / 2.0);
    const double b = 0.5 * theta * half_sinc * half_sinc;
    return (Eigen::Matrix2d() << a, -b, b, a).finished();
}

}  // namespace

Matrix Manifold::retract(const Matrix& state, const Vector& delta) const {
    if (geometry == Geometry::Euclidean) {
        return state.col(0) + delta;
    }

    const double theta = delta(2);
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    Eigen::Matrix3d increment = Eigen::Matrix3d::Identity();
    increment.topLeftCorner<2, 2>() << c, -s, s, c;
    increment.topRightCorner<2, 1>() = translation_map(theta) * delta.head<2>();
    return state * increment;
}

Vector Manifold::local(const Matrix& reference, const Matrix& state) const {
    if (geometry == Geometry::Euclidean) {
        return state.col(0) - reference.col(0);
    }

    const auto inverse_rotation = reference.topLeftCorner<2, 2>().transpose();
    const Eigen::Matrix2d rotation = inverse_rotation * state.topLeftCorner<2, 2>();
    const double theta = std::atan2(rotation(1, 0), rotation(0, 0));
    const Eigen::Vector2d translation =
        inverse_rotation * (state.topRightCorner<2, 1>() - reference.topRightCorner<2, 1>());
    Eigen::Vector3d delta;
    delta.head<2>() = translation_map(theta).partialPivLu().solve(translation);
    delta(2) = theta;
    return delta;
}

Matrix Manifold::local_jacobian(const Vector& delta) const {
    if (geometry == Geometry::Euclidean) {
        return Matrix::Identity(dofs, dofs);
    }

    const double theta = delta(2);
    const double theta2 = theta * theta;
    const double c = std::abs(theta) < 0.1
        ? theta * (1.0 / 6.0 - theta2 / 120.0 + theta2 * theta2 / 5040.0
                   - theta2 * theta2 * theta2 / 362880.0)
        : (theta - std::sin(theta)) / theta2;
    const double half_sinc = sinc(theta / 2.0);
    const double d = 0.5 * half_sinc * half_sinc;
    const Eigen::Vector2d perpendicular(-delta(1), delta(0));

    Eigen::Matrix3d right_jacobian = Eigen::Matrix3d::Identity();
    right_jacobian.topLeftCorner<2, 2>() = translation_map(-theta);
    right_jacobian.topRightCorner<2, 1>() = c * delta.head<2>() + d * perpendicular;
    return right_jacobian.partialPivLu().solve(Eigen::Matrix3d::Identity());
}

}  // namespace my_gbp
