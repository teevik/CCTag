/*
 * Copyright 2026, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#ifndef CCTAG_PORTABLE_SYCL_LEVELS_HPP
#define CCTAG_PORTABLE_SYCL_LEVELS_HPP

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace cctag {
namespace portable {

/// A view of an image that lies row by row in one buffer
template <typename T>
struct Plane {
    T* data;
    std::uint32_t width;
    std::uint32_t height;

    /// The same plane, read only
    operator Plane<const T>() const {
        return {data, width, height};
    }

    /// The pixel in row y, column x
    T& operator[](int y, int x) const {
        return data[std::size_t(y) * width + x];
    }

    /// The pixel at an index in scan order
    T& operator[](std::size_t index) const {
        return data[index];
    }

    /// The number of pixels
    std::size_t size() const {
        return std::size_t(width) * height;
    }
};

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

    /// Makes room for at least `size` items. Growing throws away the items it held
    void reserve(std::size_t size) {
        if (size > capacity) {
            release();
            items = sycl::malloc_device<T>(size, queue);
            capacity = size;
        }
    }

    /// Copies `host` to the start of the array, growing it first if needed. Does not wait, so
    /// `host` has to outlive the copy
    void upload(std::span<const T> host) {
        reserve(host.size());
        queue.memcpy(items, host.data(), host.size_bytes());
    }

    /// Copies the start of the array into `host`, and waits
    void download(std::span<T> host) {
        queue.memcpy(host.data(), items, host.size_bytes()).wait();
    }

  private:
    // Waits for the queue first, since a running kernel may still use the memory
    void release() {
        if (items != nullptr) {
            queue.wait();
            sycl::free(items, queue);
            items = nullptr;
            capacity = 0;
        }
    }

    sycl::queue queue;
    T* items = nullptr;
    std::size_t capacity = 0;
};

/// The width and height of an image
struct Shape {
    std::uint32_t width;
    std::uint32_t height;

    bool operator==(const Shape&) const = default;

    /// The number of pixels
    std::size_t size() const {
        return std::size_t(width) * height;
    }
};

/// The shapes of `count` pyramid levels, each half as wide and high as the one before
inline std::vector<Shape>
pyramid_shapes(std::uint32_t width, std::uint32_t height, std::uint32_t count) {
    std::vector<Shape> shapes;
    for (std::uint32_t level = 0; level < count; ++level) {
        shapes.push_back({width, height});
        width /= 2;
        height /= 2;
    }
    return shapes;
}

/// One image per pyramid level, in device memory. The levels lie one after another in a single
/// buffer, so one kernel can run over every level of the frame. A frame index is the index of a
/// pixel in that buffer
template <typename T>
class Levels {
  public:
    /// Images of the given shapes, level 0 first
    Levels(sycl::queue& queue, std::span<const Shape> shapes) :
        buffer(queue, total_pixels(shapes)) {
        T* level_start = buffer.data();
        for (const Shape shape : shapes) {
            planes.push_back({level_start, shape.width, shape.height});
            level_start += shape.size();
        }
    }

    /// The image of a level
    Plane<T> operator[](std::size_t level) const {
        return planes[level];
    }

    /// The number of levels
    std::size_t count() const {
        return planes.size();
    }

    /// The frame index of the first pixel of a level
    std::uint32_t first_index(std::size_t level) const {
        return planes[level].data - buffer.data();
    }

    /// The whole buffer, starting with level 0
    T* data() const {
        return buffer.data();
    }

    /// The number of pixels of all levels together
    std::size_t size() const {
        return planes.back().data + planes.back().size() - buffer.data();
    }

  private:
    static std::size_t total_pixels(std::span<const Shape> shapes) {
        std::size_t pixels = 0;
        for (const Shape shape : shapes) {
            pixels += shape.size();
        }
        return pixels;
    }

    DeviceArray<T> buffer;
    std::vector<Plane<T>> planes;
};

} // namespace portable
} // namespace cctag

#endif
