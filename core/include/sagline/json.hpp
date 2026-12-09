// A very small JSON writer, enough for alerts and reports. Avoids pulling a
// JSON library onto the aircraft computer.
#pragma once

#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace sagline {

class JsonObject {
public:
    JsonObject& num(const std::string& k, double v, int digits = 4) {
        key(k);
        if (!std::isfinite(v)) { out_ << "null"; return *this; }
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.*f", digits, v);
        out_ << trim_zeros(buf);
        return *this;
    }
    JsonObject& integer(const std::string& k, long long v) { key(k); out_ << v; return *this; }
    JsonObject& boolean(const std::string& k, bool v) { key(k); out_ << (v ? "true" : "false"); return *this; }
    JsonObject& str(const std::string& k, const std::string& v) { key(k); out_ << quote(v); return *this; }
    JsonObject& raw(const std::string& k, const std::string& json) { key(k); out_ << json; return *this; }
    JsonObject& nums(const std::string& k, const std::vector<double>& v, int digits = 4) {
        key(k);
        out_ << '[';
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) out_ << ',';
            char buf[64];
            std::snprintf(buf, sizeof buf, "%.*f", digits, v[i]);
            out_ << (std::isfinite(v[i]) ? trim_zeros(buf) : std::string("null"));
        }
        out_ << ']';
        return *this;
    }
    JsonObject& strs(const std::string& k, const std::vector<std::string>& v) {
        key(k);
        out_ << '[';
        for (size_t i = 0; i < v.size(); ++i) out_ << (i ? "," : "") << quote(v[i]);
        out_ << ']';
        return *this;
    }
    std::string done() const { return "{" + out_.str() + "}"; }

    static std::string quote(const std::string& s) {
        std::string r = "\"";
        for (char c : s) {
            if (c == '"' || c == '\\') { r += '\\'; r += c; }
            else if (c == '\n') r += "\\n";
            else r += c;
        }
        return r + "\"";
    }

private:
    void key(const std::string& k) {
        if (!first_) out_ << ',';
        first_ = false;
        out_ << quote(k) << ':';
    }
    static std::string trim_zeros(std::string s) {
        if (s.find('.') == std::string::npos) return s;
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
        if (s == "-0") s = "0";
        return s;
    }
    std::ostringstream out_;
    bool first_ = true;
};

inline std::string json_array(const std::vector<std::string>& items) {
    std::string r = "[";
    for (size_t i = 0; i < items.size(); ++i) r += (i ? ",\n" : "\n") + items[i];
    return r + "\n]";
}

}  // namespace sagline
