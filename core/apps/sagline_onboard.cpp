// The onboard program: replays a scanner feed as if in flight and writes
// live alerts plus the end-of-flight span, tree and timing files.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <sys/stat.h>

#include "sagline/config.hpp"
#include "sagline/pipeline.hpp"
#include "sagline/stream.hpp"

using namespace sagline;

namespace {
const char* kUsage =
    "usage: sagline_onboard --stream FLIGHT.sls --config C.cfg --out DIR\n"
    "                       [--model M.smlp] [--device gpu|cpu] [--rate-scale K]\n"
    "  --rate-scale K  replay K times faster than recorded (K = 3.6 turns the\n"
    "                  DALES 2 feed of ~0.55 M pts/s into 2 M pts/s)\n";
}

int main(int argc, char** argv) {
    std::string stream, config, out, model_path;
    PipelineOptions opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) { std::fprintf(stderr, "missing value after %s\n%s", a.c_str(), kUsage); return 2; }
        const std::string v = argv[++i];
        if (a == "--stream") stream = v;
        else if (a == "--config") config = v;
        else if (a == "--out") out = v;
        else if (a == "--model") model_path = v;
        else if (a == "--device") opt.device = v;
        else if (a == "--rate-scale") opt.rate_scale = std::atof(v.c_str());
        else { std::fprintf(stderr, "unknown argument %s\n%s", a.c_str(), kUsage); return 2; }
    }
    if (stream.empty() || config.empty() || out.empty()) { std::fputs(kUsage, stderr); return 2; }
    try {
        const Config cfg = Config::load(config);
        if (model_path.empty()) model_path = cfg.str("model.path");
        const MlpModel model = MlpModel::load(model_path);
        StreamHeader head;
        PointCloud pc;
        read_stream(stream, head, pc);
        mkdir(out.c_str(), 0755);
        opt.alerts_path = out + "/alerts.jsonl";
        const PipelineResult r = run_pipeline(cfg, model, head, pc, opt);
        write_outputs(out, cfg, head, r, opt);
        int p[5] = {0, 0, 0, 0, 0};
        for (const TreeRecord& t : r.trees) ++p[std::min(std::max(t.priority, 1), 4)];
        std::printf("{\"tile\":\"%s\",\"points\":%zu,\"supports\":%zu,\"spans\":%zu,\"trees\":%zu,\"p1\":%d,\"p2\":%d,\"p3\":%d,\"p4\":%d,\"alerts\":%zu}\n",
                    head.tile_id.c_str(), pc.size(), r.supports.size(), r.spans.size(), r.trees.size(), p[1], p[2], p[3], p[4], r.alerts);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sagline_onboard: %s\n", e.what());
        return 1;
    }
    return 0;
}
