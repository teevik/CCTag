/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#ifndef CCTAG_PORTABLE_SYCL_FRAME_HPP
#define CCTAG_PORTABLE_SYCL_FRAME_HPP

#include <cctag/portable/sycl/Stages.hpp>

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace cctag {
namespace portable {

/// An array in device memory that frees itself
template <typename T>
class DeviceArray {
  public:
    explicit DeviceArray(sycl::queue& queue, std::size_t size = 0) :
        queue(queue) {
        reserve(size);
    }

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    ~DeviceArray() {
        release();
    }

    T* data() const {
        return items;
    }

    /// Makes room for `size` items. Growing loses the items
    void reserve(std::size_t size) {
        if (size > room) {
            release();
            items = sycl::malloc_device<T>(size, queue);
            room = size;
        }
    }

    /// Copies `host` to the start of the array, growing it first if needed
    void upload(std::span<const T> host) {
        reserve(host.size());
        queue.memcpy(items, host.data(), host.size_bytes());
    }

    /// Copies the start of the array into `host`, and waits
    void download(std::span<T> host) {
        queue.memcpy(host.data(), items, host.size_bytes()).wait();
    }

  private:
    // Waits, since a kernel can still use the memory
    void release() {
        if (items != nullptr) {
            queue.wait();
            sycl::free(items, queue);
            items = nullptr;
            room = 0;
        }
    }

    sycl::queue queue;
    T* items = nullptr;
    std::size_t room = 0;
};

/// The device memory of every level of a frame. Each kind of image is one buffer with every level
/// one after another, so hysteresis can run on the whole frame
struct Frame {
    DeviceArray<std::uint8_t> sources;
    DeviceArray<std::int16_t> dxs;
    DeviceArray<std::int16_t> dys;
    DeviceArray<Mark> maps;
    DeviceArray<std::int32_t> parents;
    DeviceArray<std::uint8_t> edges;
    DeviceArray<std::int32_t> numbers;
    /// A number per row of every level
    DeviceArray<std::int32_t> rows;
    /// A number per cell of every level
    DeviceArray<std::int32_t> cells;
    /// The edges of every level, one level after another. Descend makes room for them
    DeviceArray<Edge> edge_list;
    /// The edges of each level, views into `edge_list`
    std::vector<std::span<Edge>> lists;
    /// Temporary image the size of level 0, can be reused between passes
    DeviceArray<float> scratch;
    /// Views into the buffers, level 0 first
    std::vector<Level> levels;

    Frame(sycl::queue& queue, std::uint32_t width, std::uint32_t height, std::uint32_t count) :
        sources(queue, frame_size(width, height, count)),
        dxs(queue, frame_size(width, height, count)),
        dys(queue, frame_size(width, height, count)),
        maps(queue, frame_size(width, height, count)),
        parents(queue, frame_size(width, height, count)),
        edges(queue, frame_size(width, height, count)),
        numbers(queue, frame_size(width, height, count)),
        rows(queue, frame_rows(height, count)),
        cells(queue, frame_cells(width, height, count)),
        edge_list(queue),
        lists(count),
        scratch(queue, std::size_t(width) * height) {
        std::uint32_t first = 0;
        std::uint32_t first_row = 0;
        std::uint32_t first_cell = 0;
        for (std::uint32_t i = 0; i < count; ++i) {
            levels.push_back(
                Level{
                    .width = width,
                    .height = height,
                    .source = sources.data() + first,
                    .dx = dxs.data() + first,
                    .dy = dys.data() + first,
                    .map = maps.data() + first,
                    .parent = parents.data() + first,
                    .edges = edges.data() + first,
                    .numbers = numbers.data() + first,
                    .rows = rows.data() + first_row,
                    .cells = cells.data() + first_cell,
                    .first = first
                }
            );

            first += width * height;
            first_row += height;
            first_cell += cells_per_row(width) * height;
            width /= 2;
            height /= 2;
        }
    }

    /// Whether the frame holds images of this size
    bool fits(std::uint32_t width, std::uint32_t height, std::uint32_t count) const {
        return levels.size() == count
            && count > 0
            && levels[0].width == width
            && levels[0].height == height;
    }

    /// The pixels of every level together
    static std::size_t frame_size(std::uint32_t width, std::uint32_t height, std::uint32_t count) {
        std::size_t size = 0;
        for (std::uint32_t i = 0; i < count; ++i) {
            size += std::size_t(width >> i) * (height >> i);
        }
        return size;
    }

    /// The rows of every level together
    static std::size_t frame_rows(std::uint32_t height, std::uint32_t count) {
        std::size_t rows = 0;
        for (std::uint32_t i = 0; i < count; ++i) {
            rows += height >> i;
        }
        return rows;
    }

    /// The cells of every level together
    static std::size_t frame_cells(std::uint32_t width, std::uint32_t height, std::uint32_t count) {
        std::size_t cells = 0;
        for (std::uint32_t i = 0; i < count; ++i) {
            cells += std::size_t(cells_per_row(width >> i)) * (height >> i);
        }
        return cells;
    }
};

} // namespace portable
} // namespace cctag

#endif
