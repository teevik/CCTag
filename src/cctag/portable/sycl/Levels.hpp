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

/// A view of image with given width and height in contiguous buffer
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

    /// The pixel at index i in scan order
    T& operator[](std::size_t i) const {
        return data[i];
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
    for (std::uint32_t i = 0; i < count; ++i, width /= 2, height /= 2) {
        shapes.push_back({width, height});
    }
    return shapes;
}

/// One image per pyramid level in device memory. They are one buffer with every level one after
/// another, so a kernel can run on the whole frame
template <typename T>
class Levels {
  public:
    /// Images of the given shapes, level 0 first
    Levels(sycl::queue& queue, std::span<const Shape> shapes) :
        buffer(queue, pixels_of(shapes)) {
        T* first = buffer.data();
        for (const Shape shape : shapes) {
            planes.push_back({first, shape.width, shape.height});
            first += shape.size();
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

    /// The frame index of the first pixel of a level, its index in the whole buffer
    std::uint32_t first(std::size_t level) const {
        return planes[level].data - buffer.data();
    }

    /// The whole buffer, and the pixels of every level together
    T* data() const {
        return buffer.data();
    }
    std::size_t size() const {
        return planes.back().data + planes.back().size() - buffer.data();
    }

  private:
    static std::size_t pixels_of(std::span<const Shape> shapes) {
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
