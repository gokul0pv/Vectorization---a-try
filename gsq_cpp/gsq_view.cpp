// gsq_view (C++): open a .gsq blob image, render at any scale, save PNG.
//   gsq_view IN.gsq OUT.png [--scale S] [--csv BLOBS.csv]
//   gsq_view IN.gsr OUT.png            (GSR2..GSRC: blobs + residual, 1x only)
//   gsq_view IN.gsp OUT.png            (GSP1 / GSP2: colour-index coder for screenshots, 1x only)
// Build: g++ -O3 -march=native -std=c++17 gsq_view.cpp -o gsq_view.exe -static
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>

#include "gsq.hpp"
#include "gsr.hpp"
#include "pal.hpp"

// Minimal PNG writer: zlib stored (uncompressed) blocks, no dependencies.
static uint32_t crc32(const uint8_t* d, size_t n, uint32_t c = 0) {
    static uint32_t tab[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t r = i;
            for (int k = 0; k < 8; ++k) r = r & 1 ? 0xEDB88320u ^ (r >> 1) : r >> 1;
            tab[i] = r;
        }
        init = true;
    }
    c = ~c;
    for (size_t i = 0; i < n; ++i) c = tab[(c ^ d[i]) & 0xFF] ^ (c >> 8);
    return ~c;
}

static void put32(std::vector<uint8_t>& v, uint32_t x) {
    for (int s = 24; s >= 0; s -= 8) v.push_back(uint8_t(x >> s));
}

static void chunk(std::ofstream& f, const char* type, const std::vector<uint8_t>& data) {
    std::vector<uint8_t> c;
    put32(c, uint32_t(data.size()));
    c.insert(c.end(), type, type + 4);
    c.insert(c.end(), data.begin(), data.end());
    std::vector<uint8_t> crc;
    put32(crc, crc32(c.data() + 4, c.size() - 4));
    f.write(reinterpret_cast<const char*>(c.data()), std::streamsize(c.size()));
    f.write(reinterpret_cast<const char*>(crc.data()), 4);
}

static void write_png(const std::string& path, const std::vector<uint8_t>& rgb, int w, int h) {
    std::vector<uint8_t> raw;
    raw.reserve(size_t(h) * (size_t(w) * 3 + 1));
    for (int y = 0; y < h; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), rgb.begin() + size_t(y) * w * 3, rgb.begin() + size_t(y + 1) * w * 3);
    }
    std::vector<uint8_t> z = {0x78, 0x01};
    uint32_t a = 1, b = 0;
    for (uint8_t v : raw) { a = (a + v) % 65521; b = (b + a) % 65521; }
    for (size_t o = 0; o < raw.size() || o == 0; o += 65535) {
        size_t len = std::min<size_t>(65535, raw.size() - o);
        z.push_back(o + len >= raw.size() ? 1 : 0);
        z.push_back(uint8_t(len)); z.push_back(uint8_t(len >> 8));
        z.push_back(uint8_t(~len)); z.push_back(uint8_t(~len >> 8));
        z.insert(z.end(), raw.begin() + o, raw.begin() + o + len);
        if (len == 0) break;
    }
    put32(z, (b << 16) | a);
    std::vector<uint8_t> ihdr;
    put32(ihdr, uint32_t(w)); put32(ihdr, uint32_t(h));
    ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});
    std::ofstream f(path, std::ios::binary);
    const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    f.write(reinterpret_cast<const char*>(sig), 8);
    chunk(f, "IHDR", ihdr);
    chunk(f, "IDAT", z);
    chunk(f, "IEND", {});
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: gsq_view IN.gsq OUT.png [--scale S] [--csv BLOBS.csv]\n";
        return 2;
    }
    float scale = 1.f;
    std::string csv;
    for (int i = 3; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--scale") scale = std::stof(argv[i + 1]);
        else if (a == "--csv") csv = argv[i + 1];
    }
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto t0 = clk::now();
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), {});
    if (buf.size() >= 4 && std::memcmp(buf.data(), "GSR", 3) == 0 && ((buf[3] >= '2' && buf[3] <= '9') || (buf[3] >= 'A' && buf[3] <= 'C'))) {
        int w, h;
        std::vector<uint8_t> px;
        try { px = gsr::decode(buf, &w, &h); } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
        auto t1 = clk::now();
        write_png(argv[2], px, w, h);
        std::printf("GSR, %zu bytes -> %dx%d | decode %.1f ms\n", buf.size(), w, h, ms(t0, t1));
        return 0;
    }
    if (buf.size() >= 12 && std::memcmp(buf.data(), "GSP", 3) == 0 && (buf[3] >= '1' && buf[3] <= '3')) {   // uint16 H, W, float32 lam, coded pixels
        uint16_t h16, w16;
        std::memcpy(&h16, buf.data() + 4, 2);
        std::memcpy(&w16, buf.data() + 6, 2);
        std::vector<uint8_t> px(size_t(h16) * w16 * 3);
        std::vector<int32_t> ids(size_t(h16) * w16);
        gsq::detail::Decoder d(buf.data() + 12, buf.size() - 12);
        gsr::detail::MixIO io{&d};
        gspal::walk(io, h16, w16, px.data(), ids.data(), 0.0, buf[3] - '0', nullptr);
        auto t1 = clk::now();
        write_png(argv[2], px, w16, h16);
        std::printf("GSP%c, %zu bytes -> %dx%d | decode %.1f ms\n", char(buf[3]), buf.size(), int(w16), int(h16), ms(t0, t1));
        return 0;
    }
    if (buf.size() >= 10 && std::memcmp(buf.data(), "GSH1", 4) == 0) {   // hybrid: gsimg/hybrid.py
        uint16_t h16, w16;
        std::memcpy(&h16, buf.data() + 4, 2);
        std::memcpy(&w16, buf.data() + 6, 2);
        const int H = h16, W = w16, tile = buf[8], kind = buf[9];
        const int th = (H + tile - 1) / tile, tw = (W + tile - 1) / tile;
        size_t o = 10;
        std::vector<uint8_t> skip(size_t(H) * W, uint8_t(kind == 1));
        if (kind == 2) {
            for (int ty = 0; ty < th; ++ty)
                for (int tx = 0; tx < tw; ++tx) {
                    const int b = ty * tw + tx;
                    if (!((buf[o + size_t(b / 8)] >> (7 - b % 8)) & 1)) continue;
                    for (int y = ty * tile; y < std::min(H, (ty + 1) * tile); ++y)
                        for (int x = tx * tile; x < std::min(W, (tx + 1) * tile); ++x) skip[size_t(y) * W + x] = 1;
                }
            o += size_t(th * tw + 7) / 8;
        }
        uint32_t n;
        std::memcpy(&n, buf.data() + o, 4);
        o += 4;
        std::vector<uint8_t> px(size_t(H) * W * 3, 0);
        if (n) {
            std::vector<int32_t> ids(size_t(H) * W);
            gsq::detail::Decoder d(buf.data() + o + 12, n - 12);
            gsr::detail::MixIO io{&d};
            gspal::walk(io, H, W, px.data(), ids.data(), 0.0, buf[o + 3] - '0', kind == 2 ? skip.data() : nullptr);
        }
        if (o + n < buf.size()) {
            int w, h;
            std::vector<uint8_t> photo;
            try { photo = gsr::decode(std::vector<uint8_t>(buf.begin() + long(o + n), buf.end()), &w, &h); }
            catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
            for (size_t i = 0; i < skip.size(); ++i)
                if (skip[i]) std::memcpy(&px[i * 3], &photo[i * 3], 3);
        }
        auto t1 = clk::now();
        write_png(argv[2], px, W, H);
        std::printf("GSH1, %zu bytes -> %dx%d | decode %.1f ms\n", buf.size(), W, H, ms(t0, t1));
        return 0;
    }
    gsq::Blobs B;
    try { B = gsq::decode(buf); } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
    auto t1 = clk::now();
    int w, h;
    auto img = gsq::render(B, scale, &w, &h);
    auto t2 = clk::now();
    std::vector<uint8_t> px(img.size());
    for (size_t i = 0; i < img.size(); ++i) px[i] = uint8_t(std::clamp(img[i], 0.f, 1.f) * 255.f + 0.5f);
    write_png(argv[2], px, w, h);
    if (!csv.empty()) {
        std::ofstream c(csv);
        c << "x,y,shape_a,shape_b,shape_c,red,green,blue\n";
        for (size_t i = 0; i < B.size(); ++i)
            c << B.xy[2 * i] << ',' << B.xy[2 * i + 1] << ',' << B.l[3 * i] << ',' << B.l[3 * i + 1] << ','
              << B.l[3 * i + 2] << ',' << B.rgb[3 * i] << ',' << B.rgb[3 * i + 1] << ',' << B.rgb[3 * i + 2] << '\n';
    }
    auto t3 = clk::now();
    std::printf("%zu blobs, %zu bytes -> %dx%d | decode %.1f ms, render %.1f ms, png %.1f ms\n",
                B.size(), buf.size(), w, h, ms(t0, t1), ms(t1, t2), ms(t2, t3));
    return 0;
}
