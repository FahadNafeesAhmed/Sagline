#include "sagline/geo.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace sagline {

namespace {
constexpr double kGrs80F = 1.0 / 298.257222101;
constexpr double kPi = 3.14159265358979323846;
}  // namespace

UtmZone utm_zone_for_epsg(int epsg) {
    UtmZone z;
    if (epsg >= 26901 && epsg <= 26923) { z.zone = epsg - 26900; z.f = kGrs80F; }
    else if (epsg >= 32601 && epsg <= 32660) { z.zone = epsg - 32600; }
    else if (epsg >= 32701 && epsg <= 32760) { z.zone = epsg - 32700; z.north = false; }
    else if (epsg >= 25828 && epsg <= 25838) { z.zone = epsg - 25800; z.f = kGrs80F; }
    else if (epsg == 3067) { z.zone = 35; z.f = kGrs80F; }
    else throw std::runtime_error("unsupported map projection EPSG:" + std::to_string(epsg));
    return z;
}

LatLon utm_to_latlon(const UtmZone& z, double easting, double northing) {
    const double k0 = 0.9996;
    const double a = z.a, e2 = z.f * (2.0 - z.f), ep2 = e2 / (1.0 - e2);
    const double x = easting - 500000.0;
    const double y = z.north ? northing : northing - 10000000.0;
    const double e4 = e2 * e2, e6 = e4 * e2;
    const double mu = (y / k0) / (a * (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0));
    const double s = std::sqrt(1.0 - e2);
    const double e1 = (1.0 - s) / (1.0 + s);
    const double e1_2 = e1 * e1, e1_3 = e1_2 * e1, e1_4 = e1_3 * e1;
    const double phi1 = mu + (1.5 * e1 - 27.0 * e1_3 / 32.0) * std::sin(2 * mu) +
                        (21.0 * e1_2 / 16.0 - 55.0 * e1_4 / 32.0) * std::sin(4 * mu) +
                        (151.0 * e1_3 / 96.0) * std::sin(6 * mu) + (1097.0 * e1_4 / 512.0) * std::sin(8 * mu);
    const double sp = std::sin(phi1), cp = std::cos(phi1), tp = std::tan(phi1);
    const double C1 = ep2 * cp * cp, T1 = tp * tp;
    const double w = 1.0 - e2 * sp * sp;
    const double N1 = a / std::sqrt(w), R1 = a * (1.0 - e2) / (w * std::sqrt(w));
    const double D = x / (N1 * k0), D2 = D * D, D3 = D2 * D, D4 = D3 * D, D5 = D4 * D, D6 = D5 * D;
    const double phi = phi1 - (N1 * tp / R1) *
                                  (D2 / 2.0 - (5.0 + 3.0 * T1 + 10.0 * C1 - 4.0 * C1 * C1 - 9.0 * ep2) * D4 / 24.0 +
                                   (61.0 + 90.0 * T1 + 298.0 * C1 + 45.0 * T1 * T1 - 252.0 * ep2 - 3.0 * C1 * C1) * D6 / 720.0);
    const double lam = (D - (1.0 + 2.0 * T1 + C1) * D3 / 6.0 +
                        (5.0 - 2.0 * C1 + 28.0 * T1 - 3.0 * C1 * C1 + 8.0 * ep2 + 24.0 * T1 * T1) * D5 / 120.0) / cp;
    const double lon0 = (z.zone - 1) * 6.0 - 180.0 + 3.0;
    return {phi * 180.0 / kPi, lon0 + lam * 180.0 / kPi};
}

}  // namespace sagline
