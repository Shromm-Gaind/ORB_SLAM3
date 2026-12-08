/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós,
 * University of Zaragoza. Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of
 * Zaragoza.
 *
 * Modifications Copyright (C) 2026 Shromm Gaind.
 * Added 2026: the outline of what moves, from dense stereo depth.
 *
 * ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
 * License as published by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
 * the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with ORB-SLAM3.
 * If not, see <http://www.gnu.org/licenses/>.
 */

#include "MoverOutline.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace dense_mapping {

namespace {

bool seen(float disparity)
{
    return std::isfinite(disparity) && disparity > 0.0f;
}

float middle(std::vector<float>& values)
{
    if (values.empty())
        return 0.0f;
    const std::size_t at = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(at), values.end());
    return values[at];
}

} // namespace

Bodies find_bodies(const OutlineCells& cells, float ground_px, const OutlineConfig& config)
{
    const int width = cells.width, height = cells.height;
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    Bodies found;
    found.width = width;
    found.height = height;
    found.of.assign(count, -1);
    if (count == 0)
        return found;

    const float* d = cells.disparity;
    const int span = std::max(1, static_cast<int>(std::ceil(config.upright_px / std::max(ground_px, 1e-3f))));
    const float bar = config.upright_share * ground_px * static_cast<float>(span);
    const std::size_t reach = static_cast<std::size_t>(span) * static_cast<std::size_t>(width);
    const bool fitted = cells.left_right_px && cells.left_down_px;
    std::vector<std::uint8_t> stands(count, 0), moves(count, 0);
    for (int v = 0; v < height; ++v)
        for (int u = 0; u < width; ++u)
        {
            const std::size_t at = static_cast<std::size_t>(v) * width + u;
            if (!seen(d[at]))
                continue;
            const bool above = v >= span && seen(d[at - reach]) && std::abs(d[at] - d[at - reach]) < bar;
            const bool below = v + span < height && seen(d[at + reach]) && std::abs(d[at] - d[at + reach]) < bar;
            stands[at] = above || below;
            const float across = std::max(config.moved_px, config.moved_share * cells.still_px[at]);
            const float along = std::max(config.apart_px, config.apart_share * d[at]);
            const float apart = cells.apart_px ? cells.apart_px[at] : 0.0f;
            moves[at] = cells.left_px[at] > across || (std::isfinite(apart) && std::abs(apart) > along);
        }

    const auto joined = [&](std::size_t a, std::size_t b) {
        return stands[b] && std::abs(d[a] - d[b]) < config.joined_px + config.joined_share * std::min(d[a], d[b]);
    };
    std::vector<float> apart, disparity, still, left;
    std::vector<std::uint8_t> taken(count, 0), kept;
    std::vector<std::size_t> body;
    for (std::size_t first = 0; first < count; ++first)
    {
        if (!stands[first] || taken[first])
            continue;
        body.assign(1, first);
        taken[first] = 1;
        std::size_t moving = 0;
        for (std::size_t next = 0; next < body.size(); ++next)
        {
            const std::size_t at = body[next];
            moving += moves[at];
            const int u = static_cast<int>(at % static_cast<std::size_t>(width));
            const int v = static_cast<int>(at / static_cast<std::size_t>(width));
            const std::size_t beside[4] = {at - 1, at + 1, at - static_cast<std::size_t>(width), at + static_cast<std::size_t>(width)};
            const bool within[4] = {u > 0, u + 1 < width, v > 0, v + 1 < height};
            for (int side = 0; side < 4; ++side)
                if (within[side] && !taken[beside[side]] && joined(at, beside[side]))
                {
                    taken[beside[side]] = 1;
                    body.push_back(beside[side]);
                }
        }
        if (static_cast<float>(body.size()) < config.least_part * static_cast<float>(count))
            continue;

        Body one;
        one.cells = static_cast<int>(body.size());
        apart.clear();
        disparity.clear();
        still.clear();
        double sumU = 0, sumV = 0;
        for (std::size_t at : body)
        {
            sumU += static_cast<double>(at % static_cast<std::size_t>(width));
            sumV += static_cast<double>(at / static_cast<std::size_t>(width));
            disparity.push_back(d[at]);
            still.push_back(cells.still_px[at]);
            if (cells.apart_px && std::isfinite(cells.apart_px[at]))
                apart.push_back(cells.apart_px[at]);
        }
        one.u = static_cast<float>(sumU / static_cast<double>(body.size()));
        one.v = static_cast<float>(sumV / static_cast<double>(body.size()));
        one.disparity = middle(disparity);
        double spread = 0;
        for (std::size_t at : body)
        {
            const double du = static_cast<double>(at % static_cast<std::size_t>(width)) - one.u;
            const double dv = static_cast<double>(at / static_cast<std::size_t>(width)) - one.v;
            spread += du * du + dv * dv;
        }
        one.radius = static_cast<float>(std::sqrt(spread / static_cast<double>(body.size())));
        const bool comes = 2 * apart.size() >= body.size() &&
                           std::abs(middle(apart)) > config.body_apart_px + config.body_apart_share * one.disparity;
        one.moves = static_cast<float>(moving) >= config.least_moving * static_cast<float>(body.size()) || comes;

        if (fitted)
        {
            kept.assign(body.size(), 1);
            for (int pass = 0; pass < 2; ++pass)
            {
                double n = 0, mu = 0, mv = 0, mx = 0, my = 0;
                for (std::size_t i = 0; i < body.size(); ++i)
                {
                    const std::size_t at = body[i];
                    if (!kept[i] || !std::isfinite(cells.left_right_px[at]) || !std::isfinite(cells.left_down_px[at]))
                    {
                        kept[i] = 0;
                        continue;
                    }
                    n += 1;
                    mu += static_cast<double>(at % static_cast<std::size_t>(width));
                    mv += static_cast<double>(at / static_cast<std::size_t>(width));
                    mx += cells.left_right_px[at];
                    my += cells.left_down_px[at];
                }
                if (n < 8)
                    break;
                mu /= n;
                mv /= n;
                mx /= n;
                my /= n;
                double across = 0, about = 0;
                for (std::size_t i = 0; i < body.size(); ++i)
                    if (kept[i])
                    {
                        const std::size_t at = body[i];
                        const double du = static_cast<double>(at % static_cast<std::size_t>(width)) - mu;
                        const double dv = static_cast<double>(at / static_cast<std::size_t>(width)) - mv;
                        across += du * (cells.left_right_px[at] - mx) + dv * (cells.left_down_px[at] - my);
                        about += du * du + dv * dv;
                    }
                if (about <= 0)
                    break;
                const double scale = across / about;
                double off = 0;
                left.clear();
                for (std::size_t i = 0; i < body.size(); ++i)
                {
                    if (!kept[i])
                    {
                        left.push_back(0.0f);
                        continue;
                    }
                    const std::size_t at = body[i];
                    const double du = static_cast<double>(at % static_cast<std::size_t>(width)) - mu;
                    const double dv = static_cast<double>(at / static_cast<std::size_t>(width)) - mv;
                    const double rx = cells.left_right_px[at] - mx - scale * du;
                    const double ry = cells.left_down_px[at] - my - scale * dv;
                    off += rx * rx + ry * ry;
                    left.push_back(static_cast<float>(std::sqrt(rx * rx + ry * ry)));
                }
                const double noise = std::sqrt(off / std::max(2.0 * n - 3.0, 1.0)) + 1e-3;
                one.grows_px = static_cast<float>(scale * std::sqrt(about / n));
                one.sure = static_cast<float>(std::abs(scale) * std::sqrt(about) / noise);
                if (pass == 1)
                {
                    const float grows = std::abs(one.grows_px), stepped = middle(still);
                    one.moves = one.moves || (grows >= std::max(config.grows_px, config.moved_share * stepped) && one.sure >= config.grows_sure);
                    one.hints = grows >= std::max(config.hint_px, 0.5f * config.moved_share * stepped) && one.sure >= config.hint_sure;
                    break;
                }
                std::vector<float> sorted;
                for (std::size_t i = 0; i < body.size(); ++i)
                    if (kept[i])
                        sorted.push_back(left[i]);
                const float most = 2.5f * middle(sorted) + 0.25f;
                for (std::size_t i = 0; i < body.size(); ++i)
                    if (kept[i] && left[i] > most)
                        kept[i] = 0;
            }
        }
        const int label = static_cast<int>(found.bodies.size());
        for (std::size_t at : body)
            found.of[at] = label;
        found.bodies.push_back(one);
    }
    return found;
}

Outline outline_movers(const OutlineCells& cells, float ground_px, const OutlineConfig& config)
{
    const Bodies found = find_bodies(cells, ground_px, config);
    Outline outline;
    outline.moving.assign(found.of.size(), 0);
    std::size_t covered = 0;
    for (std::size_t at = 0; at < found.of.size(); ++at)
        if (found.of[at] >= 0 && found.bodies[static_cast<std::size_t>(found.of[at])].moves)
        {
            outline.moving[at] = 255;
            ++covered;
        }
    for (const Body& body : found.bodies)
        outline.bodies += body.moves;
    outline.part = found.of.empty() ? 0.0f : static_cast<float>(covered) / static_cast<float>(found.of.size());
    return outline;
}

Outline MoverTracks::update(const Bodies& found)
{
    constexpr float kFades = 0.8f, kOutlined = 1.5f, kLetGo = 0.5f, kSlack = 4.0f, kNear = 0.75f;
    constexpr int kMostMissed = 2;
    std::vector<int> taken(found.bodies.size(), -1);
    std::vector<Track> next;
    for (Track& track : tracks_)
    {
        const float pu = track.u + (track.missed ? 0.0f : track.du), pv = track.v + (track.missed ? 0.0f : track.dv);
        int best = -1;
        float nearest = 0.0f;
        for (std::size_t i = 0; i < found.bodies.size(); ++i)
        {
            const Body& body = found.bodies[i];
            if (taken[i] >= 0)
                continue;
            const float apart = std::hypot(body.u - pu, body.v - pv);
            const float size = static_cast<float>(body.cells) / static_cast<float>(std::max(track.cells, 1));
            const float depth = body.disparity / std::max(track.disparity, 1e-3f);
            if (apart > kNear * (body.radius + track.radius) + kSlack || size < 0.4f || size > 2.5f || depth < 0.6f || depth > 1.7f)
                continue;
            if (best < 0 || apart < nearest)
            {
                best = static_cast<int>(i);
                nearest = apart;
            }
        }
        track.shown *= kFades;
        if (best < 0)
        {
            if (++track.missed <= kMostMissed)
                next.push_back(track);
            continue;
        }
        const Body& body = found.bodies[static_cast<std::size_t>(best)];
        taken[static_cast<std::size_t>(best)] = static_cast<int>(next.size());
        track.du = 0.5f * (track.du + body.u - track.u);
        track.dv = 0.5f * (track.dv + body.v - track.v);
        track.u = body.u;
        track.v = body.v;
        track.radius = body.radius;
        track.disparity = body.disparity;
        track.cells = body.cells;
        track.missed = 0;
        track.shown += body.moves ? 1.0f : body.hints ? 0.5f : 0.0f;
        track.outlined = track.outlined ? track.shown > kLetGo : track.shown >= kOutlined;
        next.push_back(track);
    }
    for (std::size_t i = 0; i < found.bodies.size(); ++i)
        if (taken[i] < 0)
        {
            const Body& body = found.bodies[i];
            taken[i] = static_cast<int>(next.size());
            next.push_back(Track{body.u, body.v, body.radius, body.disparity, 0.0f, 0.0f,
                                 body.moves ? 1.0f : body.hints ? 0.5f : 0.0f, body.cells, 0, false});
        }
    tracks_ = std::move(next);

    Outline outline;
    outline.moving.assign(found.of.size(), 0);
    std::size_t covered = 0;
    for (std::size_t at = 0; at < found.of.size(); ++at)
        if (found.of[at] >= 0 && tracks_[static_cast<std::size_t>(taken[static_cast<std::size_t>(found.of[at])])].outlined)
        {
            outline.moving[at] = 255;
            ++covered;
        }
    for (std::size_t i = 0; i < found.bodies.size(); ++i)
        outline.bodies += tracks_[static_cast<std::size_t>(taken[i])].outlined;
    outline.part = found.of.empty() ? 0.0f : static_cast<float>(covered) / static_cast<float>(found.of.size());
    return outline;
}

std::vector<std::uint8_t> widened(const std::vector<std::uint8_t>& cells, int width, int height, int margin)
{
    std::vector<std::uint8_t> rows(cells.size(), 0), out(cells.size(), 0);
    for (int v = 0; v < height; ++v)
        for (int u = 0; u < width; ++u)
        {
            std::uint8_t any = 0;
            for (int x = std::max(u - margin, 0); x <= std::min(u + margin, width - 1) && !any; ++x)
                any = cells[static_cast<std::size_t>(v) * width + x];
            rows[static_cast<std::size_t>(v) * width + u] = any ? 255 : 0;
        }
    for (int v = 0; v < height; ++v)
        for (int u = 0; u < width; ++u)
        {
            std::uint8_t any = 0;
            for (int y = std::max(v - margin, 0); y <= std::min(v + margin, height - 1) && !any; ++y)
                any = rows[static_cast<std::size_t>(y) * width + u];
            out[static_cast<std::size_t>(v) * width + u] = any ? 255 : 0;
        }
    return out;
}

} // namespace dense_mapping
