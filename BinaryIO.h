#ifndef BOSE_BINARY_IO_H
#define BOSE_BINARY_IO_H
#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace binary_io {
// Format: magic, nine little-endian uint64 values, two IEEE float64 values.
// kind (1=lattice, 2=density), C,T,X,Y,Z,step,measurements,seed,mu,dt.
constexpr char magic[8] = {'B','C','L','B','I','N','0','1'};
constexpr std::uintmax_t header_bytes = 96;
struct Header {
    std::array<std::uint64_t, 9> integers;
    std::array<double, 2> reals;
};
inline void check_platform() {
    const std::uint16_t one = 1;
    static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
                  "Binary snapshots require IEEE float64");
    static_assert(sizeof(std::complex<double>) == 16, "Unexpected complex layout");
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
        throw std::runtime_error("Binary snapshot I/O requires a little-endian host");
}
inline Header header(std::uint64_t kind, std::uint64_t step,
                     std::uint64_t measurements, std::uint64_t seed) {
    return {{{kind, COMPONENTS, TAUSIZE, XSIZE, YSIZE, ZSIZE,
              step, measurements, seed}}, {{MU, DT}}};
}
inline void write_header(std::ostream& out, const Header& h) {
    check_platform();
    out.write(magic, 8);
    out.write(reinterpret_cast<const char*>(h.integers.data()), 72);
    out.write(reinterpret_cast<const char*>(h.reals.data()), 16);
}
inline Header read_header(std::istream& in) {
    check_platform();
    char tag[8];
    Header h{};
    in.read(tag, 8);
    if (std::memcmp(tag, magic, 8) != 0)
        throw std::runtime_error("Unsupported binary snapshot format");
    in.read(reinterpret_cast<char*>(h.integers.data()), 72);
    in.read(reinterpret_cast<char*>(h.reals.data()), 16);
    return h;
}
inline void write_data(std::ostream& out, const void* ptr, std::size_t bytes) {
    const char* data = static_cast<const char*>(ptr);
    while (bytes) {
        const auto count = std::min<std::size_t>(bytes, 8 * 1024 * 1024);
        out.write(data, static_cast<std::streamsize>(count));
        data += count;
        bytes -= count;
    }
}
inline void read_data(std::istream& in, void* ptr, std::size_t bytes) {
    char* data = static_cast<char*>(ptr);
    while (bytes) {
        const auto count = std::min<std::size_t>(bytes, 8 * 1024 * 1024);
        in.read(data, static_cast<std::streamsize>(count));
        data += count;
        bytes -= count;
    }
}
// Close successfully before publishing the final filename. Failed writes leave .tmp.
inline void write_snapshot(const std::string& path, const Header& h,
                           const void* first, std::size_t first_bytes,
                           const void* second = nullptr, std::size_t second_bytes = 0) {
    const auto temporary = path + ".tmp";
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(temporary, std::ios::binary | std::ios::trunc);
    write_header(out, h);
    write_data(out, first, first_bytes);
    if (second_bytes) write_data(out, second, second_bytes);
    out.close();
    std::filesystem::rename(temporary, path);
}
} // namespace binary_io
#endif
