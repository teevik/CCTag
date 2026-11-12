/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/Identification.hpp>
#include <cctag/geometry/2DTransform.hpp>
#include <cctag/geometry/Circle.hpp>
#include <cctag/optimization/conditioner.hpp>
#include <cctag/portable/CenterSearch.hpp>
#include <cctag/portable/Identify.hpp>
#include <cctag/portable/Label.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <list>
#include <stdexcept>
#include <vector>

namespace cctag {
namespace portable {

namespace {

using numerical::geometry::Ellipse;

/// The variants of the center search, each one step from the one before. Chosen with the
/// environment variable CCTAG_PORTABLE_CENTER, read once
enum class Variant {
    /// identify_step_2 of the reference
    reference,
    /// A copy of the reference search, the cost over pairs of cuts
    pairs,
    /// The cost from per-sample sums over the cuts
    sums,
    /// Sums, with each cut's bounds checked at every grid point, on the plain structs of
    /// CenterSearch.hpp
    parallel,
    /// `parallel` as one SYCL kernel for all candidates, sycl/08_Center.cpp. The default
    device,
};

Variant variant() {
    static const Variant chosen = [] {
        const char* name = std::getenv("CCTAG_PORTABLE_CENTER");
        if (!name || std::strcmp(name, "device") == 0) {
            return Variant::device;
        }
        if (std::strcmp(name, "parallel") == 0) {
            return Variant::parallel;
        }
        if (std::strcmp(name, "reference") == 0) {
            return Variant::reference;
        }
        if (std::strcmp(name, "pairs") == 0) {
            return Variant::pairs;
        }
        if (std::strcmp(name, "sums") == 0) {
            return Variant::sums;
        }
        throw std::invalid_argument(
            "CCTAG_PORTABLE_CENTER must be reference, pairs, sums, parallel or device"
        );
    }();
    return chosen;
}

/// The mean squared difference between the signals of all pairs of cuts in the image. Copied
/// from costFunctionGlob
float pair_cost(const std::vector<ImageCut>& cuts, bool& readable) {
    float res = 0;
    std::size_t res_size = 0;
    for (std::size_t i = 0; i < cuts.size() - 1; ++i) {
        for (std::size_t j = i + 1; j < cuts.size(); ++j) {
            if (!cuts[i].outOfBounds() && !cuts[j].outOfBounds()) {
                const auto& is = cuts[i].imgSignal();
                const auto& js = cuts[j].imgSignal();
                for (std::size_t ii = 0; ii < js.size(); ++ii) {
                    res += std::pow(is[ii] - js[ii], 2);
                }
                ++res_size;
            }
        }
    }
    if (res_size == 0) {
        readable = false;
        return std::numeric_limits<float>::max();
    }
    return res / res_size;
}

// The same mean from per-sample sums over the n cuts in the image:
// sum_k (n * squares_k - sums_k^2) / (n(n-1)/2)
float sum_cost(const std::vector<ImageCut>& cuts, bool& readable) {
    const std::size_t samples = cuts.front().imgSignal().size();
    std::vector<float> sums(samples, 0.f);
    std::vector<float> squares(samples, 0.f);
    int n = 0;
    for (const ImageCut& cut : cuts) {
        if (cut.outOfBounds()) {
            continue;
        }
        for (std::size_t k = 0; k < samples; ++k) {
            const float s = cut.imgSignal()[k];
            sums[k] += s;
            squares[k] += s * s;
        }
        ++n;
    }
    if (n < 2) {
        readable = false;
        return std::numeric_limits<float>::max();
    }

    float total = 0.f;
    for (std::size_t k = 0; k < samples; ++k) {
        total += float(n) * squares[k] - sums[k] * sums[k];
    }
    const int pairs = n * (n - 1) / 2;
    // Rounding can leave the sum just below zero where the cuts agree, which pairs never do
    return std::max(total, 0.f) / float(pairs);
}

// Searches the imaged center as the reference does, writing it and its homography into the marker
// and the signals at it into the cuts. Copied from refineConicFamilyGlob (part A and the signals
// of part B) and imageCenterOptimizationGlob
// Conditions:
// - A cut that leaves the image at one grid point stays out for every later point and the ID
//   read, as getSignals sets ImageCut::outOfBounds and nothing resets it
// - False if no point of a grid is readable. The reference then writes an uninitialised point
//   into the marker; this copy leaves the last center
bool search_sticky(
    CCTag& marker,
    std::vector<ImageCut>& cuts,
    const cv::Mat& src,
    const Parameters& params,
    bool sums,
    float& residual
) {
    const Ellipse& ellipse = marker.rescaledOuterEllipse();
    const std::size_t grid_size = params._imagedCenterNGridSample;
    const float max_semi_axis = std::max(ellipse.a(), ellipse.b());

    // The reference halves the grid until it is finer than 0.02 px
    float neighbour_size = params._imagedCenterNeighbourSize;
    while (neighbour_size * max_semi_axis > 0.02) {
        std::vector<Point2d<Eigen::Vector3f>> points;
        identification::getNearbyPoints(
            ellipse,
            marker.centerImg(),
            points,
            neighbour_size,
            grid_size,
            identification::GRID
        );

        bool found = false;
        residual = std::numeric_limits<float>::max();
        Point2d<Eigen::Vector3f> best_point = marker.centerImg();
        Eigen::Matrix3f best_homography = marker.homography();
        for (const Point2d<Eigen::Vector3f>& point : points) {
            Eigen::Matrix3f homography;
            identification::computeHomographyFromEllipseAndImagedCenter(ellipse, point, homography);
            identification::getSignals(cuts, homography, src);

            bool readable = true;
            const float res = sums ? sum_cost(cuts, readable) : pair_cost(cuts, readable);
            if (!readable) {
                continue;
            }
            found = true;
            if (res < residual) {
                residual = res;
                best_point = point;
                best_homography = homography;
            }
        }
        if (!found) {
            return false;
        }

        marker.centerImg() = best_point;
        marker.homography() = best_homography;
        neighbour_size /= float((grid_size - 1) / 2);
    }

    identification::getSignals(cuts, marker.homography(), src);
    return true;
}

Matrix to_matrix(const Eigen::Matrix3f& e) {
    Matrix a;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            a.m[i][j] = e(i, j);
        }
    }
    return a;
}

Eigen::Matrix3f to_eigen(const Matrix& a) {
    Eigen::Matrix3f e;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            e(i, j) = a.m[i][j];
        }
    }
    return e;
}

Image image_of(const cv::Mat& src) {
    return {src.data, src.cols, src.rows, int(src.step)};
}

// Prepares everything the center search of a candidate needs that doesn't depend on the grid
// point. Copied from refineConicFamilyGlob, getNearbyPoints and
// computeHomographyFromEllipseAndImagedCenter
CenterSearch
prepare(const CCTag& marker, const std::vector<ImageCut>& cuts, const Parameters& params) {
    if (cuts.size() > max_cuts
        || cuts.front().imgSignal().size() > max_samples
        || params._imagedCenterNGridSample > std::size_t(max_grid_size)) {
        throw std::invalid_argument("more cuts, samples or grid points than CenterSearch holds");
    }
    const Ellipse& ellipse = marker.rescaledOuterEllipse();
    CenterSearch search;

    Eigen::Matrix3f canonic;
    Eigen::Matrix3f to_canonic;
    Eigen::Matrix3f from_canonic;
    ellipse.getCanonicForm(canonic, to_canonic, from_canonic);
    search.q11 = canonic(0, 0);
    search.q22 = canonic(1, 1);
    search.q33 = canonic(2, 2);
    search.to_canonic = to_matrix(to_canonic);
    search.from_canonic = to_matrix(from_canonic);

    // conditionerFromEllipse keeps the scale of the first ellipse it sees in a static, so the
    // matrices come from it and not from this ellipse alone
    const Eigen::Matrix3f condition = numerical::optimization::conditionerFromEllipse(ellipse);
    const Eigen::Matrix3f uncondition = condition.inverse();
    Ellipse conditioned(ellipse);
    viewGeometry::projectiveTransform(uncondition, conditioned);
    search.condition = to_matrix(condition);
    search.uncondition = to_matrix(uncondition);
    search.conditioned_axis = std::max(conditioned.a(), conditioned.b());

    search.start = {marker.x(), marker.y()};
    search.neighbour_size = params._imagedCenterNeighbourSize;
    search.grid_size = int(params._imagedCenterNGridSample);

    // The reference halves the grid until it is finer than 0.02 px
    const float max_semi_axis = std::max(ellipse.a(), ellipse.b());
    float size = search.neighbour_size;
    search.iterations = 0;
    while (size * max_semi_axis > 0.02) {
        ++search.iterations;
        size /= float((search.grid_size - 1) / 2);
    }

    search.signal_begin = cuts.front().beginSig();
    search.sample_count = int(cuts.front().imgSignal().size());
    search.cut_count = int(cuts.size());
    for (int i = 0; i < search.cut_count; ++i) {
        search.cut_stops[i] = {cuts[i].stop().x(), cuts[i].stop().y()};
    }
    return search;
}

// Reads the signals at the found center into the cuts for the ID read
// - A cut that leaves the image at the center is left out, as the center's cost leaves it out.
//   After the device search a sample within rounding of the image edge can fall on the other side
void read_cuts(
    const CenterSearch& search,
    const CenterResult& result,
    Image image,
    std::vector<ImageCut>& cuts
) {
    const Matrix inverted = inverse(result.homography);
    for (int i = 0; i < search.cut_count; ++i) {
        const Line line = line_of(search, inverted, i);
        float* signal = cuts[i].imgSignal().data();
        cuts[i].setOutOfBounds(
            !read_signal(image, result.homography, line, search.sample_count, signal)
        );
    }
}

// Reads the marker's ID from the signals along its cuts at the found center. Copied from
// refineConicFamilyGlob (part B after getSignals) and identify_step_2 (after
// refineConicFamilyGlob)
// Steps:
// - The median over the cuts in the image of each sample is a barcode. Its range normalises the
//   residual, and over 2.7 the search counts as diverged
// - orazioDistanceRobust gives each cut's nearest ID, and the ID most cuts agree on wins
// - Pushes the marker's ellipses from the homography
int read_id(
    CCTag& marker,
    const std::vector<ImageCut>& cuts,
    float residual,
    const identification::RadiusRatioBank& radius_ratios,
    const Parameters& params
) {
    std::vector<std::size_t> correct_cut_indices;
    correct_cut_indices.reserve(cuts.size());
    for (std::size_t i = 0; i < cuts.size(); ++i) {
        if (!cuts[i].outOfBounds()) {
            correct_cut_indices.push_back(i);
        }
    }

    const std::size_t signal_size = cuts[0].imgSignal().size();
    std::vector<float> bar_code(signal_size);
    std::vector<float> signal_along_x(correct_cut_indices.size());
    for (std::size_t i = 0; i < signal_size; ++i) {
        for (std::size_t k = 0; k < correct_cut_indices.size(); ++k) {
            signal_along_x[k] = cuts[correct_cut_indices[k]].imgSignal()[i];
        }
        bar_code[i] = identification::computeMedian(signal_along_x);
    }

    const float v_min = *std::min_element(bar_code.begin(), bar_code.end());
    const float v_max = *std::max_element(bar_code.begin(), bar_code.end());
    const float magnitude = v_max - v_min;

    residual = std::sqrt(residual) / magnitude;
    marker.setQuality(1.f / residual);
    if (residual > 2.7f) {
        return status::opti_has_diverged;
    }

    std::vector<std::list<float>> scores(radius_ratios.size());
    identification::orazioDistanceRobust(scores, radius_ratios, cuts, params._minIdentProba);

    int max_size = 0;
    int i_max = 0;
    for (int i = 0; i < int(scores.size()); ++i) {
        if (int(scores[i].size()) > max_size) {
            i_max = i;
            max_size = int(scores[i].size());
        }
    }

    float score = 0;
    for (const float proba : scores[i_max]) {
        score += proba;
    }
    score /= scores[i_max].size();

    IdSet id_set;
    id_set.reserve(6);
    marker.setId(i_max);
    marker.setIdSet(id_set);
    marker.setRadiusRatios(radius_ratios[i_max]);

    // An exception can be thrown when a degenerate ellipse is computed
    try {
        const Eigen::Matrix3f inverted = marker.homography().inverse();
        std::vector<Ellipse>& ellipses = marker.ellipses();
        for (const float radius_ratio : marker.radiusRatios()) {
            const numerical::geometry::Circle circle(1.f / radius_ratio);
            ellipses.emplace_back(inverted.transpose() * circle.matrix() * inverted);
        }
        ellipses.push_back(marker.rescaledOuterEllipse());
    } catch (...) {
        return status::degenerate;
    }

    return score > params._minIdentProba ? status::id_reliable : status::id_not_reliable;
}

} // namespace

// Identifies every candidate marker in three parts, each with a label
// Steps:
// - Cut selection: identify_step_1 of the reference
// - Center search: the variant from CCTAG_PORTABLE_CENTER, by default `device`
// - ID read: read_id, a copy of the end of the reference
// The `reference` variant runs identify_step_2, which holds both the center search and the ID read
void identify(
    Pipeline& pipeline,
    CCTag::List& markers,
    const cv::Mat& src,
    const CCTagMarkersBank& bank,
    const Parameters& params
) {
    const std::size_t count = markers.size();
    std::vector<std::vector<ImageCut>> cuts(count);
    std::vector<int> status(count, -1);

    {
        const Label label("cut selection");
        int i = 0;
        for (const CCTag& marker : markers) {
            status[i] = identification::identify_step_1(i, marker, cuts[i], src, params);
            ++i;
        }
    }

    const Variant chosen = variant();
    if (chosen == Variant::parallel || chosen == Variant::device) {
        const Image image = image_of(src);
        // The candidates that reach the search, one after another, and where each marker's is
        std::vector<CenterSearch> searches;
        std::vector<int> slot(count, -1);
        std::vector<CenterResult> results;
        {
            const Label label("center search");
            int i = 0;
            for (const CCTag& marker : markers) {
                if (status[i] == status::id_reliable) {
                    slot[i] = int(searches.size());
                    searches.push_back(prepare(marker, cuts[i], params));
                }
                ++i;
            }

            results.resize(searches.size());
            if (chosen == Variant::device) {
                search_centers(pipeline, searches.data(), results.data(), searches.size());
            } else {
                for (std::size_t k = 0; k < searches.size(); ++k) {
                    results[k] = search_center(searches[k], image);
                }
            }
        }

        // The stage bench reads the searches of one frame from here, see sycl/bench/main.cpp
        if (const char* path = std::getenv("CCTAG_PORTABLE_CENTER_DUMP")) {
            std::ofstream(path, std::ios::binary)
                .write(
                    reinterpret_cast<const char*>(searches.data()),
                    searches.size() * sizeof(CenterSearch)
                );
        }

        const Label label("ID read");
        int i = 0;
        for (CCTag& marker : markers) {
            if (status[i] == status::id_reliable) {
                const CenterSearch& search = searches[slot[i]];
                const CenterResult& result = results[slot[i]];
                if (result.found) {
                    marker.centerImg() = Point2d<Eigen::Vector3f>(result.center.x, result.center.y);
                    marker.homography() = to_eigen(result.homography);
                    read_cuts(search, result, image, cuts[i]);
                    status[i] =
                        read_id(marker, cuts[i], result.residual, bank.getMarkers(), params);
                } else {
                    marker.setQuality(1.f / result.residual);
                    status[i] = status::opti_has_diverged;
                }
            }
            marker.setStatus(status[i]);
            ++i;
        }
        return;
    }

    int i = 0;
    for (CCTag& marker : markers) {
        if (status[i] != status::id_reliable) {
            marker.setStatus(status[i]);
            ++i;
            continue;
        }

        if (chosen == Variant::reference) {
            const Label label("center search and ID read");
            status[i] = identification::identify_step_2(
                i,
                marker,
                cuts[i],
                bank.getMarkers(),
                src,
                nullptr,
                params
            );
        } else {
            float residual = std::numeric_limits<float>::max();
            bool found;
            {
                const Label label("center search");
                found =
                    search_sticky(marker, cuts[i], src, params, chosen == Variant::sums, residual);
            }
            const Label label("ID read");
            if (found) {
                status[i] = read_id(marker, cuts[i], residual, bank.getMarkers(), params);
            } else {
                marker.setQuality(1.f / residual);
                status[i] = status::opti_has_diverged;
            }
        }
        marker.setStatus(status[i]);
        ++i;
    }
}

} // namespace portable
} // namespace cctag
