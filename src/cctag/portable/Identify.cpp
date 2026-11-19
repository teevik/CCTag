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
#include <fstream>
#include <list>
#include <stdexcept>
#include <vector>

namespace cctag {
namespace portable {

namespace {

using numerical::geometry::Ellipse;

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
// point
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

// The barcode the cuts share: the median of each sample over the cuts in the image
std::vector<float> bar_code_of(const std::vector<ImageCut>& cuts) {
    std::vector<const ImageCut*> in_image;
    for (const ImageCut& cut : cuts) {
        if (!cut.outOfBounds()) {
            in_image.push_back(&cut);
        }
    }

    std::vector<float> bar_code(cuts.front().imgSignal().size());
    std::vector<float> samples(in_image.size());
    for (std::size_t i = 0; i < bar_code.size(); ++i) {
        for (std::size_t k = 0; k < in_image.size(); ++k) {
            samples[k] = in_image[k]->imgSignal()[i];
        }
        bar_code[i] = identification::computeMedian(samples);
    }
    return bar_code;
}

float contrast_of(const std::vector<float>& bar_code) {
    const auto range = std::minmax_element(bar_code.begin(), bar_code.end());
    return *range.second - *range.first;
}

// The ID with the most votes, the first one on a tie
int most_voted(const std::vector<std::list<float>>& votes) {
    const auto fewer = [](const std::list<float>& a, const std::list<float>& b) {
        return a.size() < b.size();
    };
    return int(std::max_element(votes.begin(), votes.end(), fewer) - votes.begin());
}

float mean_of(const std::list<float>& values) {
    float sum = 0;
    for (const float value : values) {
        sum += value;
    }
    return sum / values.size();
}

// Pushes the marker's ellipses from its homography, false if one is degenerate
bool push_ellipses(CCTag& marker) {
    try {
        const Eigen::Matrix3f inverted = marker.homography().inverse();
        std::vector<Ellipse>& ellipses = marker.ellipses();
        for (const float radius_ratio : marker.radiusRatios()) {
            const numerical::geometry::Circle circle(1.f / radius_ratio);
            ellipses.emplace_back(inverted.transpose() * circle.matrix() * inverted);
        }
        ellipses.push_back(marker.rescaledOuterEllipse());
    } catch (...) {
        return false;
    }
    return true;
}

// Reads the marker's ID from the signals along its cuts at the found center
int read_id(
    CCTag& marker,
    const std::vector<ImageCut>& cuts,
    float residual,
    const identification::RadiusRatioBank& radius_ratios,
    const Parameters& params
) {
    // The barcode's contrast normalises the residual, and over 2.7 the search counts as diverged
    const float normalised = std::sqrt(residual) / contrast_of(bar_code_of(cuts));
    marker.setQuality(1.f / normalised);
    if (normalised > 2.7f) {
        return status::opti_has_diverged;
    }

    // Each cut votes for its nearest ID with its probability, and the ID most cuts agree on wins
    std::vector<std::list<float>> votes(radius_ratios.size());
    identification::orazioDistanceRobust(votes, radius_ratios, cuts, params._minIdentProba);
    const int id = most_voted(votes);
    marker.setId(id);
    marker.setRadiusRatios(radius_ratios[id]);

    if (!push_ellipses(marker)) {
        return status::degenerate;
    }

    // The ID is reliable if its votes are on average probable enough
    const bool reliable = mean_of(votes[id]) > params._minIdentProba;
    return reliable ? status::id_reliable : status::id_not_reliable;
}

} // namespace

// Identifies every candidate marker in three parts, each with a label
// Steps:
// - Cut selection: identify_step_1 of the reference
// - Center search: on the pipeline's device, sycl/08_Center.cpp
// - ID read: read_id, a copy of the end of the reference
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
        search_centers(pipeline, searches.data(), results.data(), searches.size());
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
