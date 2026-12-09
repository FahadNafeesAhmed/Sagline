// UTM -> latitude/longitude against pyproj (PROJ 9) reference values.
#include <cstdio>
#include <stdexcept>

#include "check.hpp"
#include "sagline/geo.hpp"

using namespace sagline;
using sagline_test::near;

int main() {
    struct Case { int epsg; double e, n, lat, lon; };
    const Case cases[] = {
        {26910, 513750.0, 5443750.0, 49.146420745, -122.811457522},  // DALES 2 tile 5135_54435 centre
        {26910, 499000.0, 5435000.0, 49.067863688, -123.013690547},
        {26910, 650000.0, 5500000.0, 49.633903629, -120.922647107},  // 150 km off the central meridian
        {3067, 385000.0, 6672000.0, 60.168666000, 24.927457713},     // Helsinki, ETRS-TM35FIN
        {3067, 600000.0, 7500000.0, 67.598503865, 29.351853490},
        {32633, 400000.0, 5000000.0, 45.146392876, 13.727967040},
    };
    std::printf("UTM inverse vs pyproj (1e-7 deg is about 1 cm)\n");
    for (const Case& c : cases) {
        const LatLon ll = utm_to_latlon(utm_zone_for_epsg(c.epsg), c.e, c.n);
        char what[96];
        std::snprintf(what, sizeof what, "EPSG:%d %.0f %.0f latitude", c.epsg, c.e, c.n);
        near(what, ll.lat_deg, c.lat, 0.0, 1e-7);
        std::snprintf(what, sizeof what, "EPSG:%d %.0f %.0f longitude", c.epsg, c.e, c.n);
        near(what, ll.lon_deg, c.lon, 0.0, 1e-7);
    }
    bool threw = false;
    try { utm_zone_for_epsg(4326); } catch (const std::exception&) { threw = true; }
    sagline_test::truth("unsupported EPSG is refused", threw);
    return sagline_test::finish("test_geo");
}
