// Map coordinates to latitude/longitude on the aircraft, so live alerts can
// carry a position a crew can drive to without a GIS library onboard.
#pragma once

namespace sagline {

struct UtmZone {
    int zone = 0;          // 1..60
    bool north = true;
    double a = 6378137.0;  // ellipsoid semi-major axis (m)
    double f = 1.0 / 298.257223563;
};

// Supported: NAD83 / UTM north (EPSG 26901-26923), WGS 84 / UTM (32601-32660,
// 32701-32760), ETRS89 / UTM (25828-25838) and ETRS-TM35FIN (3067, which is
// UTM zone 35 on GRS80). Throws for anything else.
UtmZone utm_zone_for_epsg(int epsg);

struct LatLon {
    double lat_deg, lon_deg;
};

// Inverse transverse Mercator (Snyder 1987, USGS PP 1395, eqs. 8-18 to 8-25).
// Accurate to millimetres within a zone.
LatLon utm_to_latlon(const UtmZone& z, double easting, double northing);

}  // namespace sagline
