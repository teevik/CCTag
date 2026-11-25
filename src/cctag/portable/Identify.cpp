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

// Prepares what the center search of a candidate needs that doesn't change during the search
CenterSearch prepare(const CCTag& marker, const std::vector<ImageCut>& cuts) {
    if (cuts.size() > max_cuts || cuts.front().imgSignal().size() > max_samples) {
        throw std::invalid_argument("more cuts or samples than CenterSearch holds");
    }
    CenterSearch search;

    Eigen::Matrix3f canonic;
    Eigen::Matrix3f to_canonic;
    Eigen::Matrix3f from_canonic;
    marker.rescaledOuterEllipse().getCanonicForm(canonic, to_canonic, from_canonic);
    search.ellipse.q11 = canonic(0, 0);
    search.ellipse.q22 = canonic(1, 1);
    search.ellipse.q33 = canonic(2, 2);
    search.ellipse.to_canonic = to_matrix(to_canonic);
    search.ellipse.from_canonic = to_matrix(from_canonic);

    search.cuts.signal_begin = cuts.front().beginSig();
    search.cuts.sample_count = int(cuts.front().imgSignal().size());
    search.cuts.count = int(cuts.size());
    for (int i = 0; i < search.cuts.count; ++i) {
        search.cuts.stops[i] = {cuts[i].stop().x(), cuts[i].stop().y()};
    }
    return search;
}

// The first grid of a candidate, around the center of its outer ellipse
// - The reference narrows the grid until it is finer than 0.02 px
Grid first_grid(const CCTag& marker, const Parameters& params) {
    if (params._imagedCenterNGridSample > std::size_t(max_grid_size)) {
        throw std::invalid_argument("more grid points than Grid holds");
    }
    const Ellipse& ellipse = marker.rescaledOuterEllipse();
    Grid grid;
    grid.center = {marker.x(), marker.y()};
    grid.size = params._imagedCenterNeighbourSize;
    grid.axis = std::max(ellipse.a(), ellipse.b());
    grid.side = int(params._imagedCenterNGridSample);
    grid.residual = unreadable;
    grid.found = true;

    float size = grid.size;
    grid.remaining = 0;
    while (size * grid.axis > 0.02) {
        ++grid.remaining;
        size /= float((grid.side - 1) / 2);
    }
    return grid;
}

// Reads the signals at the found center into the cuts for the ID read
// - A cut that leaves the image at the center is left out, as the center's cost leaves it out.
//   After the device search a sample within rounding of the image edge can fall on the other side
void read_cuts(
    const CenterSearch& search,
    const Homography& homography,
    Image image,
    std::vector<ImageCut>& cuts
) {
    for (int i = 0; i < search.cuts.count; ++i) {
        float* signal = cuts[i].imgSignal().data();
        cuts[i].setOutOfBounds(!read_cut(search.cuts, i, homography, image, signal));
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

/// A candidate marker on its way through identify
struct Candidate {
    CCTag* marker;
    std::vector<ImageCut> cuts;
    int status;
};

// The stage bench reads the searches and first grids of one frame from here, see
// sycl/bench/main.cpp
void dump_for_bench(const std::vector<CenterSearch>& searches, const std::vector<Grid>& grids) {
    if (const char* path = std::getenv("CCTAG_PORTABLE_CENTER_DUMP")) {
        std::ofstream out(path, std::ios::binary);
        out.write(
            reinterpret_cast<const char*>(searches.data()),
            searches.size() * sizeof(CenterSearch)
        );
        out.write(reinterpret_cast<const char*>(grids.data()), grids.size() * sizeof(Grid));
    }
}

// Takes the center the search found and reads the candidate's ID around it
// Conditions:
// - Diverged if the search found no center
int read_center_and_id(
    Candidate& candidate,
    const CenterSearch& search,
    const Grid& grid,
    Image image,
    const CCTagMarkersBank& bank,
    const Parameters& params
) {
    CCTag& marker = *candidate.marker;
    if (!grid.found) {
        marker.setQuality(1.f / grid.residual);
        return status::opti_has_diverged;
    }

    marker.centerImg() = Point2d<Eigen::Vector3f>(grid.center.x, grid.center.y);
    const Homography homography = homography_at(search.ellipse, grid.center);
    marker.homography() = to_eigen(homography.matrix);
    read_cuts(search, homography, image, candidate.cuts);
    return read_id(marker, candidate.cuts, grid.residual, bank.getMarkers(), params);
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
    std::vector<Candidate> candidates;
    {
        const Label label("cut selection");
        for (CCTag& marker : markers) {
            const int index = int(candidates.size());
            candidates.push_back({&marker, {}, -1});
            Candidate& candidate = candidates.back();
            candidate.status =
                identification::identify_step_1(index, marker, candidate.cuts, src, params);
        }
    }

    // The candidates whose cuts are good enough to search the center of, in the order of their
    // searches and grids
    std::vector<Candidate*> searched;
    std::vector<CenterSearch> searches;
    std::vector<Grid> grids;
    {
        const Label label("center search");
        for (Candidate& candidate : candidates) {
            if (candidate.status == status::id_reliable) {
                searched.push_back(&candidate);
                searches.push_back(prepare(*candidate.marker, candidate.cuts));
                grids.push_back(first_grid(*candidate.marker, params));
            }
        }

        dump_for_bench(searches, grids);
        search_centers(pipeline, searches.data(), grids.data(), searches.size());
    }

    {
        const Label label("ID read");
        const Image image = image_of(src);
        for (std::size_t i = 0; i < searched.size(); ++i) {
            searched[i]->status =
                read_center_and_id(*searched[i], searches[i], grids[i], image, bank, params);
        }
    }

    for (const Candidate& candidate : candidates) {
        candidate.marker->setStatus(candidate.status);
    }
}

} // namespace portable
} // namespace cctag
