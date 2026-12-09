// Reads the same `key = value` .cfg files as the Python tools.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace sagline {

class Config {
public:
    static Config load(const std::string& path);
    void set(const std::string& key, const std::string& value) { values_[key] = value; }

    bool has(const std::string& key) const { return values_.count(key) != 0; }
    double num(const std::string& key) const;
    double num(const std::string& key, double fallback) const;
    std::string str(const std::string& key) const;
    std::string str(const std::string& key, const std::string& fallback) const;
    std::vector<std::string> list(const std::string& key) const;  // comma separated
    bool flag(const std::string& key, bool fallback) const;

    const std::map<std::string, std::string>& all() const { return values_; }

private:
    std::map<std::string, std::string> values_;
};

}  // namespace sagline
