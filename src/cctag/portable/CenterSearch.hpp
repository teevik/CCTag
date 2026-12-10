/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#ifndef CCTAG_PORTABLE_CENTER_SEARCH_HPP
#define CCTAG_PORTABLE_CENTER_SEARCH_HPP

// The center search of one candidate: what the host prepares, and the functions the SYCL kernels of
// sycl/08_Center.cpp run

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace cctag {
namespace portable {

/// The most cuts a candidate can have
constexpr int max_cuts = 32;

/// The most samples along a cut
constexpr int max_samples = 128;

/// The most points along one side of a grid
constexpr int max_grid_size = 8;

/// The cost of a center with fewer than two cuts in the image, above any other cost
constexpr float unreadable = std::numeric_limits<float>::max();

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

inline Point operator+(Point a, Point b) {
    return {a.x + b.x, a.y + b.y};
}

inline Point operator-(Point a, Point b) {
    return {a.x - b.x, a.y - b.y};
}

inline Point operator*(Point a, float s) {
    return {a.x * s, a.y * s};
}

inline Point operator/(Point a, float s) {
    return {a.x / s, a.y / s};
}

inline Point& operator+=(Point& a, Point b) {
    return a = a + b;
}

/// Applies a homography to a point. Copied from applyHomography in Identification.hpp
inline Point apply(const Matrix& h, Point p) {
    const float u = h.m[0][0] * p.x + h.m[0][1] * p.y + h.m[0][2];
    const float v = h.m[1][0] * p.x + h.m[1][1] * p.y + h.m[1][2];
    const float w = h.m[2][0] * p.x + h.m[2][1] * p.y + h.m[2][2];
    return {u / w, v / w};
}

/// a * b
inline Matrix multiply(const Matrix& a, const Matrix& b) {
    Matrix c;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            c.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j];
        }
    }
    return c;
}

// The inverse of a matrix from its cofactors
inline Matrix inverse(const Matrix& a) {
    const auto cofactor = [&](int i, int j) -> float {
        const int i1 = (i + 1) % 3;
        const int i2 = (i + 2) % 3;
        const int j1 = (j + 1) % 3;
        const int j2 = (j + 2) % 3;
        return a.m[i1][j1] * a.m[i2][j2] - a.m[i1][j2] * a.m[i2][j1];
    };

    const float det =
        a.m[0][0] * cofactor(0, 0) + a.m[0][1] * cofactor(0, 1) + a.m[0][2] * cofactor(0, 2);
    const float inverted_det = 1.f / det;

    Matrix b;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            b.m[i][j] = cofactor(j, i) * inverted_det;
        }
    }
    return b;
}

/// Whether a sample at p is in the image. Copied from extractSignalUsingHomography
inline bool inside(Image image, Point p) {
    return p.x >= 0.f && p.x < image.width - 1 && p.y >= 0.f && p.y < image.height - 1;
}

/// The pixel at p, interpolated from its four neighbours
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

/// The outer ellipse of a candidate in its canonical form
struct OuterEllipse {
    /// The diagonal of the canonical form
    float q11;
    float q22;
    float q33;
    /// From the image to the canonical frame
    Matrix to_canonic;
    /// From the canonical frame back to the image
    Matrix from_canonic;
};

/// The cuts of a candidate, from its center out to the outer ellipse
struct Cuts {
    /// Where the signal starts along a cut, as a fraction of the cut
    float signal_begin;
    int sample_count;
    int count;
    /// Where each cut ends, on the outer ellipse
    Point stops[max_cuts];
};

/// What the center search of one candidate needs, prepared on the host
struct CenterSearch {
    OuterEllipse ellipse;
    Cuts cuts;
};

/// A homography from the marker plane to the image, and back
struct Homography {
    Matrix matrix;
    Matrix inverted;

    Point to_image(Point p) const {
        return apply(matrix, p);
    }

    Point to_marker(Point p) const {
        return apply(inverted, p);
    }
};

// The homography that maps the marker center to `center` and the unit circle to the outer ellipse
inline Homography homography_at(const OuterEllipse& ellipse, Point center) {
    const float q11 = ellipse.q11;
    const float q22 = ellipse.q22;
    const float q33 = ellipse.q33;

    const Point canonic = apply(ellipse.to_canonic, center);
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

    const Matrix matrix = multiply(ellipse.from_canonic, h);
    return {matrix, inverse(matrix)};
}

// Reads the signal along a cut into `signal`, stepping in the marker plane
// Conditions:
// - False at the first sample outside the image
// Steps:
// - The cut's stop on the outer ellipse goes back to the marker plane
// - It starts at `signal_begin` of the way from the marker center to the stop
inline bool
read_cut(const Cuts& cuts, int cut, const Homography& homography, Image image, float* signal) {
    const Point stop = homography.to_marker(cuts.stops[cut]);
    const Point start = stop * cuts.signal_begin;
    const Point step = (stop - start) / (cuts.sample_count - 1.f);

    Point p = start;
    for (int i = 0; i < cuts.sample_count; ++i) {
        const Point sample = homography.to_image(p);
        if (!inside(image, sample)) {
            return false;
        }
        signal[i] = pixel(image, sample);
        p += step;
    }
    return true;
}

/// How much the signals of the cuts differ, kept as the sum and sum of squares of each sample
struct Agreement {
    int sample_count;
    int signals = 0;
    float sums[max_samples] = {};
    float squares[max_samples] = {};

    void add(const float* signal) {
        for (int k = 0; k < sample_count; ++k) {
            sums[k] += signal[k];
            squares[k] += signal[k] * signal[k];
        }
        ++signals;
    }

    // The squared differences between every pair of signals, averaged over the pairs
    // Conditions:
    // - `unreadable` with fewer than two signals
    float cost() const {
        if (signals < 2) {
            return unreadable;
        }

        float total = 0.f;
        for (int k = 0; k < sample_count; ++k) {
            total += float(signals) * squares[k] - sums[k] * sums[k];
        }

        const int pairs = signals * (signals - 1) / 2;
        return std::max(total, 0.f) / float(pairs);
    }
};

// The cost of a center at `center`: how much the signals of the cuts differ. At the true center
// every cut crosses the rings at the same fractions of its length, so all signals are the same.
// Conditions:
// - Leaves out the cuts that leave the image, as when the marker is partly outside it
inline float cost(const CenterSearch& search, Image image, Point center) {
    const Homography homography = homography_at(search.ellipse, center);

    Agreement agreement = {search.cuts.sample_count};
    for (int cut = 0; cut < search.cuts.count; ++cut) {
        float signal[max_samples];
        if (read_cut(search.cuts, cut, homography, image, signal)) {
            agreement.add(signal);
        }
    }
    return agreement.cost();
}

/// The grid of points a candidate's center is searched among, which narrows every iteration
struct Grid {
    /// The point in the middle, the best center so far
    Point center;
    /// The width, relative to `axis`
    float size;
    /// The larger semi-axis of the outer ellipse
    float axis;
    /// Points along one side
    int side;
    /// Iterations left until the grid is fine enough
    int remaining;
    /// The cost at `center`
    float residual;
    /// False when a grid had no point with two cuts in the image
    bool found;

    /// Whether the search still narrows this grid
    bool searching() const {
        return found && remaining > 0;
    }

    /// Point g, with g = i * side + j and i along x
    Point point(int g) const {
        const float step = size * axis / (side - 1);
        const int middle = (side - 1) / 2;

        const int i = g / side;
        const int j = g % side;
        return center + Point{float(i - middle), float(j - middle)} * step;
    }

    // Narrows the grid around its point of lowest cost, the first one on a tie
    // Conditions:
    // - Not `found` if every point is unreadable. The center stays where it was
    void narrow(const float* costs) {
        int best = 0;
        for (int g = 1; g < side * side; ++g) {
            if (costs[g] < costs[best]) {
                best = g;
            }
        }

        residual = costs[best];
        found = residual < unreadable;
        if (found) {
            center = point(best);
        }
        size /= float((side - 1) / 2);
        --remaining;
    }
};

// The first grid of a candidate, `size` wide relative to `axis` around `center`
// - The reference narrows the grid until it is finer than 0.02 px
inline Grid first_grid(Point center, float axis, float size, int side) {
    Grid grid;
    grid.center = center;
    grid.size = size;
    grid.axis = axis;
    grid.side = side;
    grid.residual = unreadable;
    grid.found = true;

    grid.remaining = 0;
    while (size * axis > 0.02) {
        ++grid.remaining;
        size /= float((side - 1) / 2);
    }
    return grid;
}

} // namespace portable
} // namespace cctag

#endif
