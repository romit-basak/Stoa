# GHSL R2023A: population and built-up volume grids (2020)

| | |
|---|---|
| **Role** | Scale features for the NYC transfer study (`src/models/flow/nyc_extras.py`, set `ghsl`): residents and built-up volume around each segment, from one global product made the same way in every city |
| **Provider** | European Commission, Joint Research Centre (JRC), Global Human Settlement Layer |
| **Licence** | CC BY 4.0. The `copyright.txt` in each product folder: "(c) European Union, 1995-2026 ... licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence. Reuse is allowed provided appropriate credit is given and any changes are indicated." Checked 2026-11-29. Commercial use and derived products allowed with attribution |
| **Attribution** | "GHSL R2023A, © European Union, 1995-2026 (CC BY 4.0)", with the citations below, and say the grids were summed within radii around each segment |
| **Access** | Tiles from `https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/`: `GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_54009_100/V1-0/tiles/`, and the same under `GHS_BUILT_V_GLOBE_R2023A/` for `GHS_BUILT_V_E2020_...` and `GHS_BUILT_V_NRES_E2020_...`. No registration. Pulled by hand for this study into `data/raw/ghsl/` (not DVC-tracked yet) |
| **Tiles** | Melbourne R14_C31; New York R5_C12 (1000 km tiles; each city's metro area lies inside one) |
| **Files** | Zipped GeoTIFFs, 2 to 66 MB each; extracted to `data/raw/ghsl/tif/` |
| **CRS / resolution** | World Mollweide (ESRI:54009), 100 m |
| **Epoch** | 2020 (the grids are modelled for 1975 to 2030 in 5-year steps) |

## Layers used

- **GHS-POP**: residents per 100 m cell, disaggregated from census counts (CIESIN GPW v4.11) using the built-up surface.
- **GHS-BUILT-V**: built-up volume (m³) per cell, from Sentinel-2 and Landsat built-up surface and a global height model.
- **GHS-BUILT-V NRES**: the non-residential part of the built-up volume.

Each is summed over the cells whose centres lie within 250, 500 and 1000 m of a segment's midpoint (`ghsl_pop_<r>`, `ghsl_builtv_<r>`, `ghsl_builtv_nres_<r>`).

## Values at the count locations

| | Melbourne sensor segments (133) | NYC count-point sidewalks (211) |
|---|---|---|
| Residents within 500 m, median | 9,465 | 15,787 |
| Built-up volume within 500 m, median (million m³) | 8.6 | 5.1 |
| Non-residential volume within 500 m, median (million m³) | 2.2 | 0.8 |
| Non-residential volume within 500 m, max (million m³) | 6.1 | 7.8 |

## Known issues

- Built-up volume comes from modelled heights at 100 m, which flatten tall cores: Midtown Manhattan's volume within 250 m is about the same as Melbourne's CBD maximum.
- One epoch (2020) stands for every count year; Melbourne's counts run from 2009 to 2026 and NYC's scored rounds from 2022 to 2025.
- GHS-POP counts residents, not workers or visitors. It is low in office cores, which is why the non-residential volume is included.

## Citations

- Schiavina M., Freire S., Carioli A., MacManus K. (2023): GHS-POP R2023A, GHS population grid multitemporal (1975-2030). European Commission, Joint Research Centre. doi:10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE
- Pesaresi M., Politis P. (2023): GHS-BUILT-V R2023A, GHS built-up volume grids derived from joint assessment of Sentinel2, Landsat, and global DEM data, multitemporal (1975-2030). European Commission, Joint Research Centre. doi:10.2905/AB2F107A-03CD-47A3-85E5-139D8EC63283
