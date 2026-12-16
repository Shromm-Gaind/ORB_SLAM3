/**
 * Flat hash table for the dense map's voxels.
 *
 * Open addressing with linear probing, keys and values in two separate
 * arrays. The point of the layout is reading: walking every voxel (to build
 * the cloud for display) scans the 8-byte keys in memory order instead of
 * chasing one heap node per voxel as std::unordered_map does, and only
 * touches the values of the voxels it keeps.
 *
 * Standard library only.
 */

#ifndef VOXELTABLE_H
#define VOXELTABLE_H

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace dense_mapping {

struct Voxel {
    // Weighted sum of point offsets from the voxel centre, the sum of
    // the weights, and the point count. Doubles: weights span several
    // orders of magnitude between near and far points, and points are
    // subtracted again when a keyframe is re-integrated.
    double sx = 0.0, sy = 0.0, sz = 0.0, sw = 0.0;
    std::uint32_t n = 0;
    // How well the points fix the voxel's height: the sums of 1/variance of
    // each point's height from its depth (for a disparity error of one pixel)
    // and from the pixel it was seen in; and of where each point lies over
    // the ground, along its ray, from its depth. See DenseMap::extract_box.
    float depth_precision = 0.0f, pixel_precision = 0.0f, sideways_precision = 0.0f;
};

class VoxelTable {
public:
    // Never a valid key: voxel keys use 63 bits.
    static constexpr std::uint64_t kEmpty = ~0ull;

    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    void clear()
    {
        std::vector<std::uint64_t>().swap(keys_);
        std::vector<Voxel>().swap(vals_);
        size_ = 0;
        shift_ = 64;
    }

    // The voxel for `key`, created zeroed if absent. The reference is valid
    // until the next insertion or erase.
    Voxel& operator[](std::uint64_t key)
    {
        if ((size_ + 1) * 10 > keys_.size() * 6) // keep the load at or below 0.6
            grow();
        const std::size_t mask = keys_.size() - 1;
        std::size_t i = slot(key);
        while (keys_[i] != kEmpty)
        {
            if (keys_[i] == key)
                return vals_[i];
            i = (i + 1) & mask;
        }
        keys_[i] = key;
        vals_[i] = Voxel();
        ++size_;
        return vals_[i];
    }

    Voxel* find(std::uint64_t key)
    {
        if (keys_.empty())
            return nullptr;
        const std::size_t mask = keys_.size() - 1;
        for (std::size_t i = slot(key); keys_[i] != kEmpty; i = (i + 1) & mask)
            if (keys_[i] == key)
                return &vals_[i];
        return nullptr;
    }

    const Voxel* find(std::uint64_t key) const
    {
        if (keys_.empty())
            return nullptr;
        const std::size_t mask = keys_.size() - 1;
        for (std::size_t i = slot(key); keys_[i] != kEmpty; i = (i + 1) & mask)
            if (keys_[i] == key)
                return &vals_[i];
        return nullptr;
    }

    // Remove `key` if present. Later entries of the same probe run are
    // shifted back, so no tombstones are left behind.
    void erase(std::uint64_t key)
    {
        if (keys_.empty())
            return;
        const std::size_t mask = keys_.size() - 1;
        std::size_t i = slot(key);
        while (keys_[i] != key)
        {
            if (keys_[i] == kEmpty)
                return;
            i = (i + 1) & mask;
        }
        std::size_t j = i;
        for (;;)
        {
            j = (j + 1) & mask;
            if (keys_[j] == kEmpty)
                break;
            // Entry j may move into the hole at i only if its home slot is
            // not cyclically inside (i, j].
            const std::size_t home = slot(keys_[j]);
            if (((j - home) & mask) >= ((j - i) & mask))
            {
                keys_[i] = keys_[j];
                vals_[i] = vals_[j];
                i = j;
            }
        }
        keys_[i] = kEmpty;
        --size_;
    }

    // Call fn(key, voxel) for every voxel whose key passes keep(key), in
    // table order. keep() is evaluated on the key array alone.
    template <typename Keep, typename Fn>
    void for_each(Keep keep, Fn fn) const
    {
        const std::size_t cap = keys_.size();
        for (std::size_t i = 0; i < cap; ++i)
        {
            const std::uint64_t key = keys_[i];
            if (key != kEmpty && keep(key))
                fn(key, vals_[i]);
        }
    }

private:
    std::size_t slot(std::uint64_t key) const noexcept
    { return static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ull) >> shift_); }

    void grow()
    {
        const std::size_t cap = keys_.empty() ? 1024 : keys_.size() * 2;
        std::vector<std::uint64_t> oldKeys(cap, kEmpty);
        std::vector<Voxel> oldVals(cap);
        oldKeys.swap(keys_);
        oldVals.swap(vals_);
        int bits = 0;
        while ((std::size_t(1) << bits) < cap)
            ++bits;
        shift_ = 64 - bits;
        const std::size_t mask = cap - 1;
        for (std::size_t k = 0; k < oldKeys.size(); ++k)
        {
            if (oldKeys[k] == kEmpty)
                continue;
            std::size_t i = slot(oldKeys[k]);
            while (keys_[i] != kEmpty)
                i = (i + 1) & mask;
            keys_[i] = oldKeys[k];
            vals_[i] = oldVals[k];
        }
    }

    std::vector<std::uint64_t> keys_; // power-of-two length, kEmpty where free
    std::vector<Voxel> vals_;
    std::size_t size_ = 0;
    int shift_ = 64; // 64 - log2(capacity)
};

} // namespace dense_mapping

#endif // VOXELTABLE_H
