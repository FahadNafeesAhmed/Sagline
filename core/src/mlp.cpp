#include <cstring>
#include <fstream>
#include <stdexcept>

#include "sagline/classify.hpp"

namespace sagline {

const char* class_name(int c) {
    static const char* names[] = {"ground", "vegetation", "wire", "support", "building", "other"};
    return (c >= 0 && c < kNumClasses) ? names[c] : "unset";
}

const std::vector<std::string>& feature_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> n = {"hag", "log_n", "zrange", "intensity"};
        const char* scales[] = {"A", "B", "C"};
        const char* shape[] = {"lin", "pla", "sca", "zshare", "dirz", "spread", "logn"};
        for (const char* s : scales)
            for (const char* f : shape) n.push_back(std::string(s) + "_" + f);
        for (const char* f : {"gap_below", "col_above", "col_log_count", "B_occupancy", "dz_B", "dz_C"}) n.push_back(f);
        return n;
    }();
    return names;
}

MlpModel MlpModel::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open model " + path);
    char magic[4];
    uint32_t version = 0, nf = 0, nl = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&version), 4);
    in.read(reinterpret_cast<char*>(&nf), 4);
    in.read(reinterpret_cast<char*>(&nl), 4);
    if (!in || std::memcmp(magic, "SMLP", 4) != 0 || version != 1)
        throw std::runtime_error(path + ": not a Sagline MLP v1 file");
    if (nf != kNumFeatures) throw std::runtime_error(path + ": model expects a different feature count");
    if (nl < 1 || nl > 5) throw std::runtime_error(path + ": unsupported layer count");
    MlpModel m;
    m.n_features = int(nf);
    m.dims.resize(nl + 1);
    for (auto& d : m.dims) {
        uint32_t v;
        in.read(reinterpret_cast<char*>(&v), 4);
        if (v == 0 || v > 128) throw std::runtime_error(path + ": layer width must be 1..128");
        d = int(v);
    }
    if (m.dims.front() != int(nf)) throw std::runtime_error(path + ": first layer width must equal the feature count");
    if (m.dims.back() != kNumClasses) throw std::runtime_error(path + ": model must output 6 classes");
    m.mean.resize(nf);
    m.scale.resize(nf);
    in.read(reinterpret_cast<char*>(m.mean.data()), nf * 4);
    in.read(reinterpret_cast<char*>(m.scale.data()), nf * 4);
    size_t total = 0;
    for (size_t l = 0; l + 1 < m.dims.size(); ++l) total += size_t(m.dims[l]) * m.dims[l + 1] + m.dims[l + 1];
    m.weights.resize(total);
    in.read(reinterpret_cast<char*>(m.weights.data()), std::streamsize(total * 4));
    if (!in) throw std::runtime_error(path + ": truncated model file");
    return m;
}

}  // namespace sagline
