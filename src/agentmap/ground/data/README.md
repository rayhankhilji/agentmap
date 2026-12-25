# Laser samples

`icesat2_<place>.csv`: buildings that a line of the ICESat-2 satellite laser crossed, with the roof height above the
street that `sources/icesat.py` read from the photons. The lines cross a city without regard to what stands there, so
unlike map tags these buildings are not mostly towers. A line that crosses only the podium of a tower measures the
podium.

| column | source | licence |
|---|---|---|
| `laser_height_m` | ICESat-2 ATL03, NASA NSIDC DAAC, doi.org/10.5067/ATLAS/ATL03.007, through OpenAltimetry | CC0-1.0 |
| `overture_id`, `lat`, `lon`, `footprint_m2` | Overture Maps, © OpenStreetMap contributors and others | ODbL-1.0 |
| `globfp_height_m` | 3D-GloBFP, Che et al. 2024, doi.org/10.5281/zenodo.15459025 | CC-BY-4.0 |

The files as a whole are under ODbL-1.0. Made in December 2026 from 17 answers of the service for Sharjah.
