/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#ifndef CCTAG_PORTABLE_CENTER_SEARCH_HPP
#define CCTAG_PORTABLE_CENTER_SEARCH_HPP

// The center search of one candidate. Everything but search_center is defined here, so that the
// host search and the SYCL kernel of sycl/08_Center.cpp compile the same functions

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace cctag {
namespace portable {

/// The most cuts a candidate can have. The reference selects 22
constexpr int max_cuts = 32;

/// The most samples along a cut. The reference takes 100
constexpr int max_samples = 128;

/// The most points along one side of the grid. The reference lays 5
constexpr int max_grid_size = 8;

/// A 3x3 matrix, row by row
struct Matrix {
    float m[3][3];
};

/// A gray image in host or device memory
struct Image {
    const std::uint8_t* pixels;
    int width;
    int height;
    /// Bytes from one row to the next
    int step;
};

/// A point of the image
struct Point {
    float x;
    float y;
};

/// A cut in the marker plane for one homography: its first sample and the step to the next
struct Line {
    Point start;
    Point step;
};

/// What the center search of one candidate needs, prepared on the host
struct CenterSearch {
    /// The diagonal of the outer ellipse in its canonical form
    float q11;
    float q22;
    float q33;
    /// From the image to the canonical frame of the outer ellipse
    Matrix to_canonic;
    /// From the canonical frame back to the image
    Matrix from_canonic;
    /// From the image to the conditioned frame the grid is laid out in
    Matrix condition;
    /// From the conditioned frame back to the image
    Matrix uncondition;
    /// The larger semi-axis of the outer ellipse in the conditioned frame
    float conditioned_axis;

    /// The center the first grid is laid around
    Point start;
    /// The width of the first grid, relative to `conditioned_axis`
    float neighbour_size;
    /// Each iteration halves the grid
    int iterations;
    /// Points along one side of the grid
    int grid_size;

    /// Where the signal starts along a cut, as a fraction of the cut
    float signal_begin;
    int sample_count;
    int cut_count;
    /// Where each cut ends, on the outer ellipse
    Point cut_stops[max_cuts];
};

/// What the center search found for one candidate
struct CenterResult {
    /// False when an iteration had no grid point with two cuts in the image
    bool found;
    Point center;
    /// From the marker plane to the image, at `center`
    Matrix homography;
    /// The cost at `center`
    float residual;
};

/// The cost of one grid point
struct Evaluation {
    Point point;
    /// False when fewer than two cuts are in the image
    bool readable;
    float residual;
    Matrix homography;
};

/// Searches the imaged center of one candidate on the level 0 image
CenterResult search_center(const CenterSearch& search, Image image);

/// Applies a homography to a point. Copied from applyHomography in Identification.hpp
inline Point apply(const Matrix& h, Point p) {
    const float u = h.m[0][0] * p.x + h.m[0][1] * p.y + h.m[0][2];
    const float v = h.m[1][0] * p.x + h.m[1][1] * p.y + h.m[1][2];
    const float w = h.m[2][0] * p.x + h.m[2][1] * p.y + h.m[2][2];
    return {u / w, v / w};
}

/// Applies a matrix to a point as Eigen's product does in condition() of conditioner.hpp, which
/// adds the last two terms first
inline Point transform(const Matrix& t, Point p) {
    const float u = t.m[0][0] * p.x + (t.m[0][1] * p.y + t.m[0][2]);
    const float v = t.m[1][0] * p.x + (t.m[1][1] * p.y + t.m[1][2]);
    const float w = t.m[2][0] * p.x + (t.m[2][1] * p.y + t.m[2][2]);
    return {u / w, v / w};
}

/// a * b, adding the terms in the order Eigen's 3x3 product does
inline Matrix multiply(const Matrix& a, const Matrix& b) {
    Matrix c;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            c.m[i][j] = a.m[i][0] * b.m[0][j] + (a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j]);
        }
    }
    return c;
}

/// Whether a sample at p is in the image. Copied from extractSignalUsingHomography
inline bool inside(Image image, Point p) {
    return p.x >= 0.f && p.x < image.width - 1 && p.y >= 0.f && p.y < image.height - 1;
}

/// The pixel at p, interpolated from its four neighbours. Copied from getPixelBilinear in
/// Identification.hpp, which halves the value
inline float pixel(Image image, Point p) {
    const int px = int(p.x);
    const int py = int(p.y);
    const std::uint8_t* p0 = image.pixels + px + py * image.step;

    const float fx = p.x - px;
    const float fy = p.y - py;
    const float fx1 = 1.0f - fx;
    const float fy1 = 1.0f - fy;

    const float w1 = fx1 * fy1;
    const float w2 = fx * fy1;
    const float w3 = fx1 * fy;
    const float w4 = fx * fy;

    return (p0[0] * w1 + p0[1] * w2 + p0[image.step] * w3 + p0[image.step + 1] * w4) / 2;
}

// The homography from the marker plane to the image that maps the marker center to `center` and
// the unit circle to the outer ellipse. Copied from computeHomographyFromEllipseAndImagedCenter,
// with the canonical form computed once by the host
inline Matrix homography_at(const CenterSearch& search, Point center) {
    const float q11 = search.q11;
    const float q22 = search.q22;
    const float q33 = search.q33;

    const Point canonic = apply(search.to_canonic, center);
    const float xc = canonic.x;
    const float yc = canonic.y;

    // Closed form for an ellipse in canonical form
    Matrix h = {{
        {q33, q22 * xc * yc, -q33 * xc},
        {0.f, -q11 * xc * xc - q33, -q33 * yc},
        {-q11 * xc, q22 * yc, -q33},
    }};
    const float scale[3] = {
        std::sqrt((q22 * q33 / q11 * (q11 * xc * xc + q22 * yc * yc + q33))),
        q33,
        std::sqrt(-q22 * (q11 * xc * xc + q33)),
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            h.m[i][j] *= scale[j];
        }
    }

    return multiply(search.from_canonic, h);
}

// The inverse of a matrix from its cofactors, in the order Eigen's 3x3 inverse computes them
inline Matrix inverse(const Matrix& a) {
    const auto cofactor = [&](int i, int j) -> float {
        const int i1 = (i + 1) % 3;
        const int i2 = (i + 2) % 3;
        const int j1 = (j + 1) % 3;
        const int j2 = (j + 2) % 3;
        return a.m[i1][j1] * a.m[i2][j2] - a.m[i1][j2] * a.m[i2][j1];
    };

    const float det =
        cofactor(0, 0) * a.m[0][0] + (cofactor(1, 0) * a.m[1][0] + cofactor(2, 0) * a.m[2][0]);
    const float inverted_det = 1.f / det;

    Matrix b;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            b.m[i][j] = cofactor(j, i) * inverted_det;
        }
    }
    return b;
}

// Where a cut lies in the marker plane. Copied from extractSignalUsingHomography
// - Its stop on the outer ellipse goes back through the inverse homography
// - It starts at `signal_begin` of the way from the marker center to the stop
inline Line line_of(const CenterSearch& search, const Matrix& inverse, int cut) {
    const Point stop = apply(inverse, search.cut_stops[cut]);
    const Point start = {stop.x * search.signal_begin, stop.y * search.signal_begin};
    const float steps = search.sample_count - 1.f;
    return {start, {(stop.x - start.x) / steps, (stop.y - start.y) / steps}};
}

// Reads the signal along a line, stepping in the marker plane, and stops at the first sample
// outside the image. Copied from extractSignalUsingHomography, which reads on past such a sample
// and keeps the old value there
inline bool
read_signal(Image image, const Matrix& homography, const Line& line, int count, float* signal) {
    Point p = line.start;
    for (int i = 0; i < count; ++i) {
        const Point sample = apply(homography, p);
        if (!inside(image, sample)) {
            return false;
        }
        signal[i] = pixel(image, sample);
        p.x += line.step.x;
        p.y += line.step.y;
    }
    return true;
}

// Grid point g of a grid `size` wide around `center`, with g = i * grid_size + j and i along x.
// Copied from getNearbyPoints
inline Point grid_point(const CenterSearch& search, Point center, float size, int g) {
    const float width = size * search.conditioned_axis;
    const float half = width / 2.f;
    const float step = width / (search.grid_size - 1);
    const Point conditioned = transform(search.condition, center);

    const int i = g / search.grid_size;
    const int j = g % search.grid_size;
    const Point grid = {conditioned.x - half + i * step, conditioned.y - half + j * step};
    return transform(search.uncondition, grid);
}

// Evaluates the cost of one grid point. Copied from costFunctionGlob, with the cost from per-sample
// sums instead of pairs of cuts
// Steps:
// - Reads the signal along every cut that stays in the image at this point. Checking its two ends
//   is not enough: a cut that crosses the line the homography sends to infinity leaves the image
//   between them
// - Sums each sample and its square over those n cuts
// - The mean of the squared differences over all n(n-1)/2 pairs of cuts is then
//   sum_k (n * squares_k - sums_k^2) / pairs
inline Evaluation evaluate(const CenterSearch& search, Image image, Point point) {
    Evaluation evaluation;
    evaluation.point = point;
    evaluation.homography = homography_at(search, point);
    const Matrix inverted = inverse(evaluation.homography);

    float sums[max_samples] = {};
    float squares[max_samples] = {};
    int n = 0;
    for (int cut = 0; cut < search.cut_count; ++cut) {
        const Line line = line_of(search, inverted, cut);
        float signal[max_samples];
        if (!read_signal(image, evaluation.homography, line, search.sample_count, signal)) {
            continue;
        }
        for (int k = 0; k < search.sample_count; ++k) {
            sums[k] += signal[k];
            squares[k] += signal[k] * signal[k];
        }
        ++n;
    }

    if (n < 2) {
        evaluation.readable = false;
        evaluation.residual = std::numeric_limits<float>::max();
        return evaluation;
    }

    float total = 0.f;
    for (int k = 0; k < search.sample_count; ++k) {
        total += float(n) * squares[k] - sums[k] * sums[k];
    }
    const int pairs = n * (n - 1) / 2;

    evaluation.readable = true;
    // Rounding can leave the sum just below zero where the cuts agree, which pairs never do
    evaluation.residual = std::max(total, 0.f) / float(pairs);
    return evaluation;
}

// Moves the result to the best of the evaluations of one grid: the lowest residual, the first
// point on a tie. Copied from imageCenterOptimizationGlob
// Conditions:
// - False, and not `found`, if no point of the grid has two cuts in the image. The center stays
//   where it was
inline bool move_to_best(CenterResult& result, const Evaluation* evaluations, int count) {
    int best = -1;
    for (int g = 0; g < count; ++g) {
        if (evaluations[g].readable
            && (best < 0 || evaluations[g].residual < evaluations[best].residual)) {
            best = g;
        }
    }

    if (best < 0) {
        result.found = false;
        result.residual = std::numeric_limits<float>::max();
        return false;
    }
    result.center = evaluations[best].point;
    result.homography = evaluations[best].homography;
    result.residual = evaluations[best].residual;
    return true;
}

/// The result before the first grid: found, at the start, with no residual yet
inline CenterResult first_result(const CenterSearch& search) {
    CenterResult result = {};
    result.found = true;
    result.center = search.start;
    result.residual = std::numeric_limits<float>::max();
    return result;
}

} // namespace portable
} // namespace cctag

#endif
