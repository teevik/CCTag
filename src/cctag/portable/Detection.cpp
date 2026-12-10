/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include <cctag/CCTag.hpp>
#include <cctag/Detection.hpp>
#include <cctag/Fitting.hpp>
#include <cctag/Multiresolution.hpp>
#include <cctag/Probe.hpp>
#include <cctag/Types.hpp>
#include <cctag/Vote.hpp>
#include <cctag/portable/Detection.hpp>
#include <cctag/portable/Identify.hpp>
#include <cctag/portable/Label.hpp>
#include <cctag/portable/Pipeline.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <list>
#include <memory>
#include <stdexcept>
#include <vector>

namespace cctag {
namespace portable {

namespace {

using numerical::geometry::Ellipse;

Plane plane(const cv::Mat& image) {
    return Plane{
        static_cast<std::uint32_t>(image.cols),
        static_cast<std::uint32_t>(image.rows),
        image.step,
        image.data
    };
}

// WIP: Code for unfinished stages is copied over temporarily

// TODO: Copied from cctagMultiresDetection in Multiresolution.cpp
void project_to_level0(CCTag& marker, const EdgePointCollection& level0) {
    const float scale = marker.scale();
    Ellipse rescaled_outer_ellipse = marker.rescaledOuterEllipse();

    std::list<EdgePoint*> points_in_hull;
    selectEdgePointInEllipticHull(level0, rescaled_outer_ellipse, scale, points_in_hull);
    if (points_in_hull.size() < 5) {
        return;
    }

    std::vector<EdgePoint*> points;
    float sm_final = 1e+10;
    outlierRemoval(points_in_hull, points, sm_final, 20.0, NO_WEIGHT, 60);
    if (points.size() < 5) {
        return;
    }

    try {
        numerical::ellipseFitting(rescaled_outer_ellipse, points);

        std::vector<DirectedPoint2d<Eigen::Vector3f>> directed_points;
        for (EdgePoint* e : points) {
            directed_points.emplace_back(e->x(), e->y(), e->dX(), e->dY());
        }
        marker.setCenterImg(
            Point2d<Eigen::Vector3f>(marker.centerImg().x() * scale, marker.centerImg().y() * scale)
        );
        marker.setRescaledOuterEllipse(rescaled_outer_ellipse);
        marker.setRescaledOuterEllipsePoints(directed_points);
    } catch (...) {
        // The marker keeps its upper level fit
    }
}

/// Adds the edges of a level to its collection, with their links
void add_edges(EdgePointCollection& edge_collection, const std::vector<Edge>& edges) {
    for (const Edge& edge : edges) {
        edge_collection.add_point(edge.x, edge.y, edge.dx, edge.dy);
    }
    for (std::size_t i = 0; i < edges.size(); ++i) {
        EdgePoint* p = edge_collection(i);
        edge_collection.set_before(p, edges[i].before);
        edge_collection.set_after(p, edges[i].after);
    }
}

// TODO: Copied from the end of vote in Vote.cpp, the winners come from the device
/// Counts the votes of every edge point, and picks the ones with enough of them as seeds
void count_votes(
    EdgePointCollection& edge_collection,
    std::vector<EdgePoint*>& seeds,
    const std::vector<Edge>& edges,
    const Parameters& params
) {
    std::vector<std::vector<int>> voters(edges.size());
    seeds.reserve(edges.size() / 2);

    for (std::size_t i = 0; i < edges.size(); ++i) {
        if (edges[i].winner < 0) {
            continue;
        }
        EdgePoint* chosen = edge_collection(edges[i].winner);
        std::vector<int>& chosen_voters = voters[edges[i].winner];
        chosen_voters.push_back(i);
        // Running average of the field line lengths of its voters
        chosen->_flowLength = (chosen->_flowLength * (chosen_voters.size() - 1) + edges[i].length)
            / chosen_voters.size();

        if (chosen_voters.size() >= params._minVotesToSelectCandidate) {
            if (chosen->_isMax == -1) {
                seeds.push_back(chosen);
            }
            chosen->_isMax = chosen_voters.size();
        }
    }
    edge_collection.create_voter_lists(voters);
}

} // namespace

void detect(
    boost::ptr_list<ICCTag>& markers,
    int pipe_id,
    std::size_t frame,
    const cv::Mat& gray_src,
    const Parameters& provided_params,
    const CCTagMarkersBank* bank,
    Probe* probe
) {
    const Label frame_label("frame");
    Pipeline& pipe = pipeline(pipe_id);

    std::unique_ptr<CCTagMarkersBank> default_bank;
    if (!bank) {
        default_bank.reset(new CCTagMarkersBank(provided_params._nCrowns));
        bank = default_bank.get();
    }

    const Parameters& params = Parameters::OverrideLoaded ? Parameters::Override : provided_params;

    std::srand(1);

    assert(gray_src.isContinuous());
    assert(gray_src.type() == CV_8U);

    const int level_count = params._numberOfProcessedMultiresLayers;
    run(pipe,
        gray_src.data,
        gray_src.cols,
        gray_src.rows,
        level_count,
        params._cannyThrLow,
        params._cannyThrHigh);

    // Hysteresis overwrites the maps, so the probe downloads them from suppress first
    std::vector<cv::Mat> suppressed;
    if (probe) {
        int width = gray_src.cols;
        int height = gray_src.rows;
        for (int i = 0; i < level_count; ++i, width /= 2, height /= 2) {
            suppressed.emplace_back(height, width, CV_8UC1);
            download_map(pipe, i, suppressed.back().ptr<Mark>());
        }
    }
    hysteresis(pipe);
    thin(pipe);

    // The device compares the gradients of two edges as they are
    if (params._angleVoting != 0) {
        throw std::domain_error(
            "thrVotingAngle must be equal to 0 or edge points gradients have to be normalized."
        );
    }
    descend(pipe, params._distSearch);
    vote(pipe, params._nCrowns, params._ratioVoting);

    // The source image and the edges of every level
    std::vector<cv::Mat> sources;
    std::vector<std::vector<Edge>> edges(level_count);
    int width = gray_src.cols;
    int height = gray_src.rows;
    for (int i = 0; i < level_count; ++i) {
        const Label label("download");
        sources.emplace_back(height, width, CV_8UC1);
        download_source(pipe, i, sources[i].data);
        edges[i].resize(edge_count(pipe, i));
        download_edge_list(pipe, i, edges[i].data());
        if (probe) {
            cv::Mat dx(height, width, CV_16SC1);
            cv::Mat dy(height, width, CV_16SC1);
            cv::Mat map(height, width, CV_8UC1);
            cv::Mat thinned(height, width, CV_8UC1);
            download_gradient(pipe, i, dx.ptr<std::int16_t>(), dy.ptr<std::int16_t>());
            download_map(pipe, i, map.ptr<Mark>());
            download_edges(pipe, i, thinned.data);
            probe->pyramid(i, plane(sources[i]));
            probe->gradient(i, plane(dx), plane(dy));
            probe->stage("suppress", i, plane(suppressed[i]));
            probe->stage("hysteresis", i, plane(map));
            probe->edges(i, plane(thinned));
        }
        width /= 2;
        height /= 2;
    }

    // Every level gets a collection of the size of level 0
    std::vector<std::unique_ptr<EdgePointCollection>> edge_collections(level_count);
    for (auto& edge_collection : edge_collections) {
        edge_collection.reset(new EdgePointCollection(gray_src.cols, gray_src.rows));
    }

    // TODO: Detect markers in SYCL
    CCTag::List found;
    for (int i = level_count - 1; i >= 0; --i) {
        const Label label("count votes and detect");
        EdgePointCollection& edge_collection = *edge_collections[i];

        std::vector<EdgePoint*> seeds;
        add_edges(edge_collection, edges[i]);
        count_votes(edge_collection, seeds, edges[i], params);
        if (seeds.size() > 1) {
            std::sort(seeds.begin(), seeds.end(), receivedMoreVoteThan);
        }

        CCTag::List level_markers;
        cctagDetectionFromEdges(
            level_markers,
            edge_collection,
            sources[i],
            seeds,
            frame,
            i,
            std::pow(2.0, i),
            params,
            nullptr
        );
        for (const CCTag& marker : level_markers) {
            found.push_back(new CCTag(marker));
        }
    }

    // Bring every marker to level 0
    for (CCTag& marker : found) {
        if (marker.pyramidLevel() > 0) {
            project_to_level0(marker, *edge_collections[0]);
        } else {
            marker.setRescaledOuterEllipsePoints(marker.points().back());
        }
    }

    // TODO: Identify markers in SYCL
    if (params._doIdentification) {
        const Label label("identify");
        identify(pipe, found, sources[0], *bank, params);
    }

    // TODO: In SYCL
    CCTag::List markers_prelim, markers_final;
    for (const CCTag& marker : found) {
        update(markers_prelim, marker);
    }
    for (const CCTag& marker : markers_prelim) {
        update(markers_final, marker);
    }
    markers_final.sort();

    markers.clear();
    for (const CCTag& marker : markers_final) {
        markers.push_back(new CCTag(marker));
    }
}

} // namespace portable
} // namespace cctag
