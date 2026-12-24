#pragma once
//
// Encoded image bytes -> pixels for AppKit's NSBitmapImageRep (frameworks_appkit_extra.inl): the formats games hand to
// +[NSBitmapImageRep imageRepWithData:] and -[NSBitmapImageRep initWithData:] (Factorio decodes every sprite, icon and
// splash screen through it as PNG, and its background image as JPEG).
//
// No build-time image library: the system libraries are opened with dlopen and only their stable public ABI is
// declared here - libpng's simplified API (png_image, png_image_begin_read_from_memory, png_image_finish_read) and
// libjpeg's jpeg_decompress_struct (jpeg_abi.hpp, both the 62 and 80 layouts). Android decodes with AImageDecoder
// (libjnigraphics, API 30+), which reads PNG, JPEG, GIF, BMP and WebP. A library that is not there is a false: the
// caller keeps the zero-filled buffer it made before. Header only; tests/test_frameworks/image_decode_test.cpp runs it
// on a PC.

#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#define MLR_IMG_HAVE_DLOPEN 0  // no system libpng16 / libjpeg here: the decode answers false
#else
#include <dlfcn.h>
#define MLR_IMG_HAVE_DLOPEN 1
#endif

namespace machlator::frameworks::img {

struct DecodedImage {
    uint32_t width = 0, height = 0;
    uint32_t samples_per_pixel = 0;  // 1 gray, 2 gray + alpha, 3 RGB, 4 RGBA; 8-bit samples, not premultiplied
    std::vector<uint8_t> pixels;     // tightly packed (bytes_per_row = width * samples_per_pixel), top to bottom
    const char* format = "";         // "PNG" or "JPEG"
    bool ok() const {
        return width != 0 && height != 0 && samples_per_pixel >= 1 && samples_per_pixel <= 4 &&
               pixels.size() == static_cast<size_t>(width) * height * samples_per_pixel;
    }
};

// libjpeg's public ABI: the struct layouts differ between libjpeg.so.62 (JPEG_LIB_VERSION 62) and libjpeg.so.8 (80),
// so jpeg_abi.hpp is included into a namespace of its own for each.
namespace jpeg62 {
#define JPEG_LIB_VERSION 62
#include "jpeg_abi.hpp"
#undef JPEG_LIB_VERSION
}  // namespace jpeg62
namespace jpeg80 {
#define JPEG_LIB_VERSION 80
#include "jpeg_abi.hpp"
#undef JPEG_LIB_VERSION
}  // namespace jpeg80

namespace detail {

// --- dlopen helpers ------------------------------------------------------------------------------------------------
template <typename Fn>
Fn load_fn(void* lib, const char* name) {
#if MLR_IMG_HAVE_DLOPEN
    return lib ? reinterpret_cast<Fn>(::dlsym(lib, name)) : nullptr;
#else
    (void)lib;
    (void)name;
    return nullptr;
#endif
}

// --- PNG: libpng 1.6 simplified API --------------------------------------------------------------------------------
// png.h's png_image, the one struct the simplified API puts on the caller's stack. Layout of libpng 1.6.0+ (ABI
// stable within 1.6): opaque, version, width, height, format, flags, colormap_entries, warning_or_error, message[64].
struct PngImage {
    void* opaque = nullptr;  // png_controlp: must start NULL
    uint32_t version = 1;    // PNG_IMAGE_VERSION
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t format = 0;     // PNG_FORMAT_* of the in-memory pixels
    uint32_t flags = 0;      // PNG_IMAGE_FLAG_*
    uint32_t colormap_entries = 0;
    uint32_t warning_or_error = 0;  // low 2 bits: 1 warning, 2 error
    char message[64] = {};
};
static_assert(sizeof(PngImage) == 104 && offsetof(PngImage, message) == 36, "libpng 1.6 png_image layout");

struct PngApi {
    int (*begin_read)(PngImage*, const void*, size_t) = nullptr;
    int (*finish_read)(PngImage*, const void*, void*, int32_t, void*) = nullptr;
    void (*free_image)(PngImage*) = nullptr;
    bool ok() const { return begin_read && finish_read && free_image; }
};

const PngApi& png_api() {
    static const PngApi api = [] {
        PngApi a;
#if MLR_IMG_HAVE_DLOPEN
        if (void* h = ::dlopen("libpng16.so.16", RTLD_NOW | RTLD_LOCAL)) {
            a.begin_read = load_fn<decltype(a.begin_read)>(h, "png_image_begin_read_from_memory");
            a.finish_read = load_fn<decltype(a.finish_read)>(h, "png_image_finish_read");
            a.free_image = load_fn<decltype(a.free_image)>(h, "png_image_free");
        }
#endif
        return a;
    }();
    return api;
}

// The PNG header: size, colour type, and whether a tRNS chunk before the pixel data adds an alpha channel the colour
// type does not name. frameworks_appkit_extra.inl's header reader uses this too, so samplesPerPixel and bitsPerPixel
// already match what the decode below produces.
struct PngHeader {
    uint32_t width = 0, height = 0;
    uint8_t bit_depth = 0, color_type = 0;
    bool has_trns = false;
};

inline uint32_t png_be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

inline bool read_png_header(const uint8_t* b, size_t n, PngHeader* h) {
    if (!b || n < 33 || std::memcmp(b, "\x89PNG\r\n\x1a\n", 8) != 0 || std::memcmp(b + 12, "IHDR", 4) != 0) return false;
    h->width = png_be32(b + 16);
    h->height = png_be32(b + 20);
    h->bit_depth = b[24];
    h->color_type = b[25];
    h->has_trns = false;
    size_t at = 8;
    while (at + 12 <= n) {
        const uint32_t len = png_be32(b + at);
        const uint8_t* type = b + at + 4;
        if (std::memcmp(type, "tRNS", 4) == 0) {
            h->has_trns = true;
            break;
        }
        if (std::memcmp(type, "IDAT", 4) == 0 || std::memcmp(type, "IEND", 4) == 0) break;
        if (len > n - at - 12) break;
        at += 12 + static_cast<size_t>(len);
    }
    return h->width != 0 && h->height != 0;
}

// Channels of the decoded 8-bit layout: gray 1, gray + alpha 2, RGB 3, RGBA 4 (palette expanded; tRNS is alpha).
inline uint32_t png_samples(const PngHeader& h) {
    switch (h.color_type) {
        case 0: return h.has_trns ? 2 : 1;
        case 2: return h.has_trns ? 4 : 3;
        case 3: return h.has_trns ? 4 : 3;
        case 4: return 2;
        case 6: return 4;
        default: return 0;
    }
}

inline bool decode_png(const uint8_t* data, size_t n, DecodedImage* out, std::string* why) {
    PngHeader h;
    if (!read_png_header(data, n, &h)) {
        if (why) *why = "not a PNG";
        return false;
    }
    const uint32_t spp = png_samples(h);
    if (spp == 0 || h.width > 65535 || h.height > 65535) {
        if (why) *why = "unsupported PNG colour type or size";
        return false;
    }
    const PngApi& api = png_api();
    if (!api.ok()) {
        if (why) *why = "libpng16.so.16 not found";
        return false;
    }
    PngImage img;
    if (!api.begin_read(&img, data, n)) {
        if (why) *why = std::string("libpng header: ") + img.message;
        api.free_image(&img);
        return false;
    }
    // PNG_FORMAT_* (8-bit channels, straight alpha): GRAY 0, GA 1, RGB 2, RGBA 3.
    img.format = spp == 1 ? 0u : (spp == 2 ? 1u : (spp == 3 ? 2u : 3u));
    if (img.width == 0 || img.height == 0 || img.width > 65535 || img.height > 65535) {
        if (why) *why = "PNG size out of supported range";
        api.free_image(&img);
        return false;
    }
    const size_t bytes = static_cast<size_t>(img.width) * img.height * spp;
    out->pixels.resize(bytes);
    if (!api.finish_read(&img, nullptr, out->pixels.data(), 0 /* tightly packed */, nullptr)) {
        if (why) *why = std::string("libpng: ") + img.message;
        api.free_image(&img);
        out->pixels.clear();
        return false;
    }
    api.free_image(&img);
    out->width = img.width;
    out->height = img.height;
    out->samples_per_pixel = spp;
    out->format = "PNG";
    return true;
}


// --- JPEG: libjpeg (ABI 62 and 80) ---------------------------------------------------------------------------------
template <class Abi>
struct JpegApi {
    typename Abi::ErrorMgr* (*std_error)(typename Abi::ErrorMgr*) = nullptr;
    void (*create)(typename Abi::DecompressPtr, int, size_t) = nullptr;
    void (*destroy)(typename Abi::DecompressPtr) = nullptr;
    void (*mem_src)(typename Abi::DecompressPtr, const unsigned char*, unsigned long) = nullptr;
    int (*read_header)(typename Abi::DecompressPtr, int) = nullptr;
    int (*start)(typename Abi::DecompressPtr) = nullptr;
    unsigned (*read_scanlines)(typename Abi::DecompressPtr, typename Abi::SampleRow*, unsigned) = nullptr;
    int (*finish)(typename Abi::DecompressPtr) = nullptr;
    bool ok() const {
        return std_error && create && destroy && mem_src && read_header && start && read_scanlines && finish;
    }
};

struct Abi62 {
    using CommonPtr = jpeg62::j_common_ptr;
    using Decompress = jpeg62::jpeg_decompress_struct;
    using DecompressPtr = jpeg62::j_decompress_ptr;
    using ErrorMgr = jpeg62::jpeg_error_mgr;
    using SampleRow = jpeg62::JSAMPROW;
    using ColorSpace = jpeg62::J_COLOR_SPACE;
    static constexpr int kVersion = 62;
    static constexpr ColorSpace kGray = jpeg62::JCS_GRAYSCALE;
    static constexpr ColorSpace kRgb = jpeg62::JCS_RGB;
    static constexpr ColorSpace kCmyk = jpeg62::JCS_CMYK;
    static constexpr ColorSpace kYcck = jpeg62::JCS_YCCK;
};

struct Abi80 {
    using CommonPtr = jpeg80::j_common_ptr;
    using Decompress = jpeg80::jpeg_decompress_struct;
    using DecompressPtr = jpeg80::j_decompress_ptr;
    using ErrorMgr = jpeg80::jpeg_error_mgr;
    using SampleRow = jpeg80::JSAMPROW;
    using ColorSpace = jpeg80::J_COLOR_SPACE;
    static constexpr int kVersion = 80;
    static constexpr ColorSpace kGray = jpeg80::JCS_GRAYSCALE;
    static constexpr ColorSpace kRgb = jpeg80::JCS_RGB;
    static constexpr ColorSpace kCmyk = jpeg80::JCS_CMYK;
    static constexpr ColorSpace kYcck = jpeg80::JCS_YCCK;
};

template <class Abi>
bool load_jpeg_api(JpegApi<Abi>& a, const char* soname) {
#if MLR_IMG_HAVE_DLOPEN
    void* h = ::dlopen(soname, RTLD_NOW | RTLD_LOCAL);
    if (!h) return false;
    a.std_error = load_fn<decltype(a.std_error)>(h, "jpeg_std_error");
    a.create = load_fn<decltype(a.create)>(h, "jpeg_CreateDecompress");
    a.destroy = load_fn<decltype(a.destroy)>(h, "jpeg_destroy_decompress");
    a.mem_src = load_fn<decltype(a.mem_src)>(h, "jpeg_mem_src");
    a.read_header = load_fn<decltype(a.read_header)>(h, "jpeg_read_header");
    a.start = load_fn<decltype(a.start)>(h, "jpeg_start_decompress");
    a.read_scanlines = load_fn<decltype(a.read_scanlines)>(h, "jpeg_read_scanlines");
    a.finish = load_fn<decltype(a.finish)>(h, "jpeg_finish_decompress");
    return a.ok();
#else
    (void)a;
    (void)soname;
    return false;
#endif
}

struct JpegLib {
    int version = 0;  // 0: no libjpeg; 62: libjpeg.so.62 layout; 80: libjpeg.so.8 layout
    JpegApi<Abi62> api62;
    JpegApi<Abi80> api80;
};

const JpegLib& jpeg_lib() {
    static const JpegLib lib = [] {
        JpegLib l;
        if (load_jpeg_api(l.api62, "libjpeg.so.62")) l.version = 62;
        else if (load_jpeg_api(l.api80, "libjpeg.so.8")) l.version = 80;
        return l;
    }();
    return lib;
}


template <class Abi>
bool decode_jpeg_with(const JpegApi<Abi>& api, const uint8_t* data, size_t n, DecodedImage* out, std::string* why) {
    using CommonPtr = typename Abi::CommonPtr;
    using Decompress = typename Abi::Decompress;
    using ErrorMgr = typename Abi::ErrorMgr;
    // libjpeg reports errors through error_exit (which does not return in an application that sets one) and checks
    // the version and sizeof(struct jpeg_decompress_struct) it was built for in jpeg_CreateDecompress.
    struct Err {
        ErrorMgr pub;
        jmp_buf jmp;
        char msg[240];
    };
    static void (*const on_error)(CommonPtr) = [](CommonPtr c) {
        auto* e = reinterpret_cast<Err*>(c->err);
        if (c->err->format_message) c->err->format_message(c, e->msg);
        std::longjmp(e->jmp, 1);
    };
    static void (*const on_warning)(CommonPtr, int) = [](CommonPtr, int) {};  // warnings are not errors
    // On the heap: what is set after setjmp is read after a longjmp or in the caller, and automatic variables
    // modified in between may not survive.
    struct Run {
        Decompress* cinfo = nullptr;
        uint8_t* pixels = nullptr;
        uint32_t width = 0, height = 0, spp = 0;
        int failed = 0;
    };
    auto* err = static_cast<Err*>(std::calloc(1, sizeof(Err)));
    auto* run = static_cast<Run*>(std::calloc(1, sizeof(Run)));
    if (!err || !run) {
        std::free(err);
        std::free(run);
        if (why) *why = "out of memory";
        return false;
    }
    if (!api.std_error(&err->pub)) {
        std::free(err);
        std::free(run);
        if (why) *why = "jpeg_std_error";
        return false;
    }
    err->pub.error_exit = on_error;
    err->pub.emit_message = on_warning;
    run->cinfo = static_cast<Decompress*>(std::calloc(1, sizeof(Decompress)));
    if (!run->cinfo) {
        std::free(err);
        std::free(run);
        if (why) *why = "out of memory";
        return false;
    }
    run->cinfo->err = &err->pub;  // libjpeg expects the caller to set it before jpeg_CreateDecompress
    if (setjmp(err->jmp) == 0) {
        api.create(run->cinfo, Abi::kVersion, sizeof(Decompress));
        api.mem_src(run->cinfo, data, static_cast<unsigned long>(n));
        if (!api.read_header(run->cinfo, 1 /* require_image */)) {
            run->failed = 1;
            if (why) *why = "no JPEG header";
        } else if (run->cinfo->jpeg_color_space == Abi::kCmyk || run->cinfo->jpeg_color_space == Abi::kYcck) {
            run->failed = 1;
            if (why) *why = "CMYK JPEG is not supported";
        } else {
            const bool gray = run->cinfo->num_components == 1;
            run->cinfo->out_color_space = gray ? Abi::kGray : Abi::kRgb;
            api.start(run->cinfo);
            run->width = run->cinfo->output_width;
            run->height = run->cinfo->output_height;
            run->spp = static_cast<uint32_t>(run->cinfo->output_components);
            if (run->width == 0 || run->height == 0 || run->spp == 0 || run->spp > 4) {
                run->failed = 1;
                if (why) *why = "unexpected JPEG dimensions or components";
            } else {
                const size_t bytes = static_cast<size_t>(run->width) * run->height * run->spp;
                run->pixels = static_cast<uint8_t*>(std::malloc(bytes));
                if (!run->pixels) {
                    run->failed = 1;
                    if (why) *why = "out of memory";
                }
                while (!run->failed && run->cinfo->output_scanline < run->cinfo->output_height) {
                    typename Abi::SampleRow row =
                        run->pixels + static_cast<size_t>(run->cinfo->output_scanline) * run->width * run->spp;
                    if (api.read_scanlines(run->cinfo, &row, 1) != 1) {
                        run->failed = 1;
                        if (why) *why = "JPEG scanline read failed";
                    }
                }
                if (!run->failed) api.finish(run->cinfo);
            }
        }
        api.destroy(run->cinfo);
        run->cinfo = nullptr;
    } else {
        run->failed = 1;
        if (why) *why = err->msg[0] ? err->msg : "libjpeg error";
        if (run->cinfo) {
            api.destroy(run->cinfo);
            run->cinfo = nullptr;
        }
    }
    std::free(err);
    std::free(run->cinfo);
    if (run->failed || !run->pixels) {
        std::free(run->pixels);
        std::free(run);
        return false;
    }
    out->width = run->width;
    out->height = run->height;
    out->samples_per_pixel = run->spp;
    out->format = "JPEG";
    out->pixels.assign(run->pixels, run->pixels + static_cast<size_t>(run->width) * run->height * run->spp);
    std::free(run->pixels);
    std::free(run);
    return true;
}

inline bool decode_jpeg(const uint8_t* data, size_t n, DecodedImage* out, std::string* why) {
    const JpegLib& lib = jpeg_lib();
    if (lib.version == 62) return decode_jpeg_with(lib.api62, data, n, out, why);
    if (lib.version == 80) return decode_jpeg_with(lib.api80, data, n, out, why);
    if (why) *why = "libjpeg.so.62 / libjpeg.so.8 not found";
    return false;
}


}  // namespace detail

// On Android the platform's own decoder (AImageDecoder, API 30+, minSdk 31): PNG, JPEG, GIF, BMP and WebP, decoded
// to RGBA_8888 with straight alpha. libjnigraphics is opened with dlopen like the other optional libraries.
#ifdef __ANDROID__
namespace detail {

struct AndroidDecoder {
    int (*create)(const void*, size_t, void**) = nullptr;
    void (*del)(void*) = nullptr;
    const void* (*header_info)(void*) = nullptr;
    int32_t (*info_width)(const void*) = nullptr;
    int32_t (*info_height)(const void*) = nullptr;
    int (*set_bitmap_format)(void*, int32_t) = nullptr;
    int (*set_unpremultiplied)(void*, bool) = nullptr;
    size_t (*min_stride)(void*) = nullptr;
    int (*decode)(void*, void*, size_t, size_t) = nullptr;
    bool ok() const {
        return create && del && header_info && info_width && info_height && set_bitmap_format && set_unpremultiplied &&
               min_stride && decode;
    }
};

const AndroidDecoder& android_decoder() {
    static const AndroidDecoder api = [] {
        AndroidDecoder a;
        if (void* h = ::dlopen("libjnigraphics.so", RTLD_NOW | RTLD_LOCAL)) {
            a.create = load_fn<decltype(a.create)>(h, "AImageDecoder_createFromBuffer");
            a.del = load_fn<decltype(a.del)>(h, "AImageDecoder_delete");
            a.header_info = load_fn<decltype(a.header_info)>(h, "AImageDecoder_getHeaderInfo");
            a.info_width = load_fn<decltype(a.info_width)>(h, "AImageDecoderHeaderInfo_getWidth");
            a.info_height = load_fn<decltype(a.info_height)>(h, "AImageDecoderHeaderInfo_getHeight");
            a.set_bitmap_format = load_fn<decltype(a.set_bitmap_format)>(h, "AImageDecoder_setAndroidBitmapFormat");
            a.set_unpremultiplied =
                load_fn<decltype(a.set_unpremultiplied)>(h, "AImageDecoder_setUnpremultipliedRequired");
            a.min_stride = load_fn<decltype(a.min_stride)>(h, "AImageDecoder_getMinimumStride");
            a.decode = load_fn<decltype(a.decode)>(h, "AImageDecoder_decodeImage");
        }
        return a;
    }();
    return api;
}

inline bool decode_android(const uint8_t* data, size_t n, DecodedImage* out, std::string* why) {
    const AndroidDecoder& api = android_decoder();
    if (!api.ok()) {
        if (why) *why = "libjnigraphics.so (AImageDecoder) not found";
        return false;
    }
    void* dec = nullptr;
    if (api.create(data, n, &dec) != 0 || !dec) {
        if (why) *why = "AImageDecoder: not a decodable image";
        return false;
    }
    const void* info = api.header_info(dec);
    const int32_t w = info ? api.info_width(info) : 0;
    const int32_t h = info ? api.info_height(info) : 0;
    // ANDROID_BITMAP_FORMAT_RGBA_8888 = 1; result 0 = success.
    if (w <= 0 || h <= 0 || api.set_bitmap_format(dec, 1) != 0 || api.set_unpremultiplied(dec, true) != 0) {
        api.del(dec);
        if (why) *why = "AImageDecoder: unsupported size or format";
        return false;
    }
    const size_t stride = api.min_stride(dec);
    const size_t bytes = stride * static_cast<size_t>(h);
    out->pixels.resize(bytes);
    const int rc = api.decode(dec, out->pixels.data(), stride, bytes);
    api.del(dec);
    if (rc != 0) {
        out->pixels.clear();
        if (why) *why = "AImageDecoder: decode failed";
        return false;
    }
    // Rows are packed (stride == width * 4 for the RGBA_8888 target this asks for); repack if not.
    out->width = static_cast<uint32_t>(w);
    out->height = static_cast<uint32_t>(h);
    out->samples_per_pixel = 4;
    out->format = "AImageDecoder";
    const size_t packed = static_cast<size_t>(w) * 4;
    if (stride != packed) {
        // Rows in the decoded buffer are `stride` bytes apart: pack them (row 0 is at the start already).
        for (int32_t y = 1; y < h; ++y) {
            std::memmove(out->pixels.data() + static_cast<size_t>(y) * packed,
                         out->pixels.data() + static_cast<size_t>(y) * stride, packed);
        }
        out->pixels.resize(packed * static_cast<size_t>(h));
    }
    return true;
}

}  // namespace detail
#endif  // __ANDROID__

// Decodes `data` (PNG or JPEG; on Android any format AImageDecoder reads) into `out`. False: not one of those
// formats, no system library, or corrupt data; `why` says which.
inline bool decode_image(const uint8_t* data, size_t n, DecodedImage* out, std::string* why) {
    if (!data || n == 0 || !out) return false;
    *out = DecodedImage{};
    std::string local_why;
    std::string* w = why ? why : &local_why;
#ifdef __ANDROID__
    if (detail::decode_android(data, n, out, w)) return true;
#endif
    if (n >= 8 && std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) == 0) return detail::decode_png(data, n, out, w);
    if (n >= 2 && data[0] == 0xFF && data[1] == 0xD8) return detail::decode_jpeg(data, n, out, w);
    if (why) *why = "not a PNG or JPEG image";
    return false;
}

}  // namespace machlator::frameworks::img

