/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/Identification.hpp>
#include <cctag/geometry/Circle.hpp>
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

/// The variants of the center search. Chosen with the environment variable CCTAG_PORTABLE_CENTER,
/// read once
enum class Variant {
    /// identify_step_2 of the reference
    reference,
    /// search_center of CenterSearch.cpp on the host, one candidate after another
    parallel,
    /// The same search as one SYCL kernel for all candidates, sycl/08_Center.cpp. The default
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
        throw std::invalid_argument("CCTAG_PORTABLE_CENTER must be reference, parallel or device");
    }();
    return chosen;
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
// point. Copied from refineConicFamilyGlob and computeHomographyFromEllipseAndImagedCenter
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

    search.axis = std::max(ellipse.a(), ellipse.b());
    search.start = {marker.x(), marker.y()};
    search.neighbour_size = params._imagedCenterNeighbourSize;
    search.grid_size = int(params._imagedCenterNGridSample);

    // The reference halves the grid until it is finer than 0.02 px
    float size = search.neighbour_size;
    search.iterations = 0;
    while (size * search.axis > 0.02) {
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
    const Matrix& homography,
    Image image,
    std::vector<ImageCut>& cuts
) {
    const Matrix inverted = inverse(homography);
    for (int i = 0; i < search.cut_count; ++i) {
        const Line line = line_of(search, inverted, i);
        float* signal = cuts[i].imgSignal().data();
        cuts[i].setOutOfBounds(!read_signal(image, homography, line, search.sample_count, signal));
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

    if (variant() == Variant::reference) {
        const Label label("center search and ID read");
        int i = 0;
        for (CCTag& marker : markers) {
            if (status[i] == status::id_reliable) {
                status[i] = identification::identify_step_2(
                    i,
                    marker,
                    cuts[i],
                    bank.getMarkers(),
                    src,
                    nullptr,
                    params
                );
            }
            marker.setStatus(status[i]);
            ++i;
        }
        return;
    }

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
        if (variant() == Variant::device) {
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
                const Matrix homography = homography_at(search, result.center);
                marker.homography() = to_eigen(homography);
                read_cuts(search, homography, image, cuts[i]);
                status[i] = read_id(marker, cuts[i], result.residual, bank.getMarkers(), params);
            } else {
                marker.setQuality(1.f / result.residual);
                status[i] = status::opti_has_diverged;
            }
        }
        marker.setStatus(status[i]);
        ++i;
    }
}

} // namespace portable
} // namespace cctag
