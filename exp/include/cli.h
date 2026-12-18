#pragma once
// cli.h -- minimal "--key value" argument parsing for the apps.

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace editann {

class Args {
public:
    Args(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a.size() < 3 || a.compare(0, 2, "--") != 0) throw std::runtime_error("unexpected argument '" + a + "'");
            std::string key = a.substr(2), val = "1";
            auto eq = key.find('=');
            if (eq != std::string::npos) {
                val = key.substr(eq + 1);
                key = key.substr(0, eq);
            } else if (i + 1 < argc && std::string(argv[i + 1]).compare(0, 2, "--") != 0) {
                val = argv[++i];
            }
            kv_[key] = val;
        }
    }
    bool has(const std::string& k) const { used_.insert(k); return kv_.count(k) > 0; }
    std::string str(const std::string& k, const std::string& def = "") const {
        used_.insert(k);
        auto it = kv_.find(k);
        return it == kv_.end() ? def : it->second;
    }
    std::string req(const std::string& k) const {
        used_.insert(k);
        auto it = kv_.find(k);
        if (it == kv_.end()) throw std::runtime_error("missing required --" + k);
        return it->second;
    }
    long long i(const std::string& k, long long def) const { return has(k) ? std::stoll(str(k)) : def; }
    double d(const std::string& k, double def) const { return has(k) ? std::stod(str(k)) : def; }
    bool b(const std::string& k, bool def) const {
        if (!has(k)) return def;
        std::string v = str(k);
        if (v == "1" || v == "true" || v == "yes" || v == "on") return true;
        if (v == "0" || v == "false" || v == "no" || v == "off") return false;
        throw std::runtime_error("--" + k + " expects 0/1");
    }
    std::vector<std::string> list(const std::string& k, const std::string& def) const {
        std::vector<std::string> out;
        std::stringstream ss(str(k, def));
        std::string t;
        while (std::getline(ss, t, ','))
            if (!t.empty()) out.push_back(t);
        return out;
    }
    // Call after all lookups: rejects misspelled options.
    void check_unused() const {
        for (const auto& p : kv_)
            if (!used_.count(p.first)) throw std::runtime_error("unknown option --" + p.first);
    }

private:
    std::map<std::string, std::string> kv_;
    mutable std::set<std::string> used_;
};

}  // namespace editann
