/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2026 Shromm Gaind.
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

#include "FastCorners.h"

#include <algorithm>
#include <cstring>

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>

namespace ORB_SLAM3
{

namespace
{

#if CV_SIMD128
#if CV_VERSION_MAJOR>4 || (CV_VERSION_MAJOR==4 && CV_VERSION_MINOR>=8)
inline cv::v_uint8x16 Above(const cv::v_uint8x16& a, const cv::v_uint8x16& b) { return cv::v_gt(a, b); }
inline cv::v_uint8x16 Both(const cv::v_uint8x16& a, const cv::v_uint8x16& b) { return cv::v_and(a, b); }
inline cv::v_uint32x4 Sum(const cv::v_uint32x4& a, const cv::v_uint32x4& b) { return cv::v_add(a, b); }
#else
inline cv::v_uint8x16 Above(const cv::v_uint8x16& a, const cv::v_uint8x16& b) { return a>b; }
inline cv::v_uint8x16 Both(const cv::v_uint8x16& a, const cv::v_uint8x16& b) { return a&b; }
inline cv::v_uint32x4 Sum(const cv::v_uint32x4& a, const cv::v_uint32x4& b) { return a+b; }
#endif
#endif

/// The ring of 16 about a pixel, as offsets in a picture of the given row step, in cv::FAST's order.
struct Ring
{
    int at[16];

    explicit Ring(int step)
        : at{3*step, 3*step+1, 2*step+2, step+3, 3, -step+3, -2*step+2, -3*step+1,
             -3*step, -3*step-1, -2*step-2, -step-3, -3, step-3, 2*step-2, 3*step-1}
    {
    }
};

int ScoreAt(const uchar* p, const Ring& ring)
{
    const int v = p[0];
    int d[25];
    for(int k=0; k<16; k++)
        d[k] = v-p[ring.at[k]];
    for(int k=16; k<25; k++)
        d[k] = d[k-16];
    int best = 0;
    for(int k=0; k<16; k++)
    {
        int lo = d[k], hi = d[k];
        for(int n=1; n<9; n++)
        {
            lo = std::min(lo, d[k+n]);
            hi = std::max(hi, d[k+n]);
        }
        best = std::max(best, std::max(lo, -hi));
    }
    return best;
}

/// The 7x7 blur with OpenCV's own fixed-point taps, read from its answer to an impulse; `exact` once a picture of noise has come out of both the same.
struct Blur
{
    int k[7];
    bool exact = false;

    Blur()
    {
        cv::Mat impulse = cv::Mat::zeros(1, 15, CV_8UC1), answer;
        impulse.at<uchar>(0, 7) = 255;
        cv::GaussianBlur(impulse, answer, cv::Size(7, 1), 2, 2, cv::BORDER_REFLECT_101);
        int sum = 0;
        for(int i=0; i<7; i++)
        {
            k[i] = answer.at<uchar>(0, 4+i);
            sum += k[i];
        }
        if(sum!=256 || k[0]!=k[6] || k[1]!=k[5] || k[2]!=k[4])
            return;
        cv::Mat noise(41, 53, CV_8UC1), ours, theirs;
        cv::RNG rng(7);
        rng.fill(noise, cv::RNG::UNIFORM, 0, 256);
        Run(noise, ours);
        cv::GaussianBlur(noise, theirs, cv::Size(7, 7), 2, 2, cv::BORDER_REFLECT_101);
        exact = cv::norm(ours, theirs, cv::NORM_INF)==0;
    }

    void Across(const uchar* row, int w, std::vector<uchar>& padded, ushort* to) const
    {
        std::memcpy(padded.data()+3, row, w);
        for(int i=1; i<=3; i++)
        {
            padded[3-i] = row[i];
            padded[w+2+i] = row[w-1-i];
        }
        const uchar* p = padded.data();
        int x = 0;
#if CV_SIMD128
        const cv::v_uint16x8 k0 = cv::v_setall_u16((ushort)k[0]), k1 = cv::v_setall_u16((ushort)k[1]),
                             k2 = cv::v_setall_u16((ushort)k[2]), k3 = cv::v_setall_u16((ushort)k[3]);
        for(; x+16<=w; x+=16)
        {
            cv::v_uint16x8 a0, a1, b0, b1, c0, c1, d0, d1, e0, e1, f0, f1, g0, g1;
            cv::v_expand(cv::v_load(p+x), a0, a1);
            cv::v_expand(cv::v_load(p+x+1), b0, b1);
            cv::v_expand(cv::v_load(p+x+2), c0, c1);
            cv::v_expand(cv::v_load(p+x+3), d0, d1);
            cv::v_expand(cv::v_load(p+x+4), e0, e1);
            cv::v_expand(cv::v_load(p+x+5), f0, f1);
            cv::v_expand(cv::v_load(p+x+6), g0, g1);
            cv::v_store(to+x, cv::v_add_wrap(cv::v_add_wrap(cv::v_mul_wrap(cv::v_add_wrap(a0, g0), k0), cv::v_mul_wrap(cv::v_add_wrap(b0, f0), k1)),
                                            cv::v_add_wrap(cv::v_mul_wrap(cv::v_add_wrap(c0, e0), k2), cv::v_mul_wrap(d0, k3))));
            cv::v_store(to+x+8, cv::v_add_wrap(cv::v_add_wrap(cv::v_mul_wrap(cv::v_add_wrap(a1, g1), k0), cv::v_mul_wrap(cv::v_add_wrap(b1, f1), k1)),
                                              cv::v_add_wrap(cv::v_mul_wrap(cv::v_add_wrap(c1, e1), k2), cv::v_mul_wrap(d1, k3))));
        }
#endif
        for(; x<w; x++)
            to[x] = (ushort)((p[x]+p[x+6])*k[0]+(p[x+1]+p[x+5])*k[1]+(p[x+2]+p[x+4])*k[2]+p[x+3]*k[3]);
    }

    void Run(const cv::Mat& src, cv::Mat& dst) const
    {
        const int w = src.cols, h = src.rows;
        cv::Mat out(h, w, CV_8UC1);
        std::vector<uchar> padded(w+6);
        std::vector<ushort> rows((size_t)7*w);
        ushort* line[7];
        for(int i=0; i<7; i++)
            line[i] = rows.data()+(size_t)i*w;
        const auto mirrored = [h](int y) { return y<0 ? -y : (y>=h ? 2*h-2-y : y); };
        for(int i=0; i<6; i++)
            Across(src.ptr<uchar>(mirrored(i-3)), w, padded, line[i]);
        for(int y=0; y<h; y++)
        {
            Across(src.ptr<uchar>(mirrored(y+3)), w, padded, line[6]);
            uchar* to = out.ptr<uchar>(y);
            int x = 0;
#if CV_SIMD128
            const cv::v_uint16x8 taps[7] = {cv::v_setall_u16((ushort)k[0]), cv::v_setall_u16((ushort)k[1]), cv::v_setall_u16((ushort)k[2]),
                                            cv::v_setall_u16((ushort)k[3]), cv::v_setall_u16((ushort)k[4]), cv::v_setall_u16((ushort)k[5]),
                                            cv::v_setall_u16((ushort)k[6])};
            const cv::v_uint32x4 half = cv::v_setall_u32(1u<<15);
            for(; x+8<=w; x+=8)
            {
                cv::v_uint32x4 lo = half, hi = half, p0, p1;
                for(int i=0; i<7; i++)
                {
                    cv::v_mul_expand(cv::v_load(line[i]+x), taps[i], p0, p1);
                    lo = Sum(lo, p0);
                    hi = Sum(hi, p1);
                }
                cv::v_pack_store(to+x, cv::v_pack(cv::v_shr<16>(lo), cv::v_shr<16>(hi)));
            }
#endif
            for(; x<w; x++)
            {
                unsigned sum = 1u<<15;
                for(int i=0; i<7; i++)
                    sum += (unsigned)line[i][x]*(unsigned)k[i];
                to[x] = (uchar)std::min(255u, sum>>16);
            }
            ushort* first = line[0];
            for(int i=0; i<6; i++)
                line[i] = line[i+1];
            line[6] = first;
        }
        dst = out;
    }
};

} // namespace

void FastScores(const cv::Mat& image, cv::Mat& scores, int x0, int y0, int x1, int y1, int over)
{
    const Ring ring((int)image.step);
    for(int y=y0; y<y1; y++)
    {
        const uchar* row = image.ptr<uchar>(y);
        uchar* to = scores.ptr<uchar>(y);
        int x = x0;
#if CV_SIMD128
        const cv::v_uint8x16 least = cv::v_setall_u8((uchar)over);
        while(x1-x0>=16 && x<x1)
        {
            if(x+16>x1)
                x = x1-16;
            const uchar* p = row+x;
            const cv::v_uint8x16 v = cv::v_load(p);
            const cv::v_uint8x16 upright = cv::v_max(cv::v_absdiff(v, cv::v_load(p+ring.at[0])), cv::v_absdiff(v, cv::v_load(p+ring.at[8])));
            const cv::v_uint8x16 level = cv::v_max(cv::v_absdiff(v, cv::v_load(p+ring.at[4])), cv::v_absdiff(v, cv::v_load(p+ring.at[12])));
            if(!cv::v_check_any(Both(Above(upright, least), Above(level, least))))
            {
                cv::v_store(to+x, cv::v_setzero_u8());
                x += 16;
                continue;
            }
            cv::v_uint8x16 best = cv::v_setzero_u8();
            for(int side=0; side<2; side++)
            {
                cv::v_uint8x16 d[16], two[16], four[16];
                for(int k=0; k<16; k++)
                {
                    const cv::v_uint8x16 other = cv::v_load(p+ring.at[k]);
                    d[k] = cv::v_sub_wrap(cv::v_max(v, other), side ? v : other);
                }
                for(int k=0; k<16; k++)
                    two[k] = cv::v_min(d[k], d[(k+1)&15]);
                for(int k=0; k<16; k++)
                    four[k] = cv::v_min(two[k], two[(k+2)&15]);
                for(int k=0; k<16; k++)
                    best = cv::v_max(best, cv::v_min(cv::v_min(four[k], four[(k+4)&15]), d[(k+8)&15]));
            }
            cv::v_store(to+x, best);
            x += 16;
        }
#endif
        for(; x<x1; x++)
            to[x] = (uchar)ScoreAt(row+x, ring);
    }
}

void FastCorners(const cv::Mat& scores, int x0, int y0, int x1, int y1, int threshold, std::vector<cv::KeyPoint>& found)
{
    const int left = x0+3, right = x1-3, top = y0+3, bottom = y1-3;
    const auto take = [&](const uchar* row, int x, int y)
    {
        const int m = row[x];
        for(int ny=std::max(y-1, top); ny<=std::min(y+1, bottom-1); ny++)
        {
            const uchar* near = scores.ptr<uchar>(ny);
            for(int nx=std::max(x-1, left); nx<=std::min(x+1, right-1); nx++)
                if((nx!=x || ny!=y) && near[nx]>=m)
                    return;
        }
        found.push_back(cv::KeyPoint((float)(x-x0), (float)(y-y0), 7.f, -1, (float)(m-1)));
    };
    for(int y=top; y<bottom; y++)
    {
        const uchar* row = scores.ptr<uchar>(y);
        int x = left;
#if CV_SIMD128
        const cv::v_uint8x16 least = cv::v_setall_u8((uchar)threshold);
        for(; x+16<=right; x+=16)
        {
            int above = cv::v_signmask(cv::v_reinterpret_as_s8(Above(cv::v_load(row+x), least)));
            for(int k=0; above; k++, above>>=1)
                if(above&1)
                    take(row, x+k, y);
        }
#endif
        for(; x<right; x++)
            if(row[x]>threshold)
                take(row, x, y);
    }
}

void GaussianBlur7(const cv::Mat& src, cv::Mat& dst)
{
    static const Blur blur;
    if(!blur.exact || src.type()!=CV_8UC1 || src.cols<8 || src.rows<8)
    {
        cv::GaussianBlur(src, dst, cv::Size(7, 7), 2, 2, cv::BORDER_REFLECT_101);
        return;
    }
    blur.Run(src, dst);
}

} // namespace ORB_SLAM3
