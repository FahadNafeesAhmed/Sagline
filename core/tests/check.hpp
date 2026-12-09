// Minimal test helpers: no test framework needed on the aircraft image.
#pragma once

#include <cmath>
#include <cstdio>
#include <string>

namespace sagline_test {

inline int& failures() { static int f = 0; return f; }

inline void near(const std::string& what, double got, double want, double rel_tol, double abs_tol = 0.0) {
    const double err = std::fabs(got - want);
    const bool ok = err <= std::max(abs_tol, rel_tol * std::fabs(want));
    std::printf("  [%s] %-52s got %.6g  want %.6g\n", ok ? " ok " : "FAIL", what.c_str(), got, want);
    if (!ok) ++failures();
}

inline void truth(const std::string& what, bool ok) {
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
    if (!ok) ++failures();
}

inline int finish(const char* suite) {
    std::printf("%s: %s (%d failures)\n", suite, failures() ? "FAILED" : "passed", failures());
    return failures() ? 1 : 0;
}

}  // namespace sagline_test
