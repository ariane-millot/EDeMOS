# EDeMOS (Electricity Demand Mapping from Open-Source data)

EDeMOS is an open-source Python framework for generating high-resolution (Uber H3 resolution 7, ~5.2 km²), spatially explicit base-year electricity demand maps in low- and middle-income countries. It currently includes calibrated multi-country configurations for **Zambia (2019)**, **Kenya (2019)**, and **Uganda (2020)**, disaggregating on-grid electricity consumption across the **residential** and **services** sectors for all three countries, plus site-level **metallic mining and mineral-processing industrial demand** for Zambia.

- **Pre-generated datasets (Zenodo):** [10.5281/zenodo.24723080](https://doi.org/10.5281/zenodo.24723080)
- **Interactive web map:** [https://endemmap-spider.github.io/](https://endemmap-spider.github.io/)
- **Methodology paper:** Millot et al. (2026), *Renewable and Sustainable Energy Transition* 9, 100138 ([doi:10.1016/j.rset.2026.100138](https://doi.org/10.1016/j.rset.2026.100138))
- **Output attribute dictionary:** [Outputs/metadata.md](Outputs/metadata.md)

*This material has been produced with support from the Climate Compatible Growth (CCG) programme, funded by UK aid from the UK government. The views expressed herein do not necessarily reflect the UK government's official policies.*

---

## Workflow steps

### 1. Create the Conda environment

Use [edemos_env.yml](edemos_env.yml) to create the environment (avoiding dependency conflicts with `gdal`, `geopandas`, `h3`, and `h3pandas`):

```bash
conda env create -f edemos_env.yml
conda activate edemos_env
```

### 2. Select the active country

Set `ACTIVE_COUNTRY` in [config.py](config.py) to `"Zambia"`, `"Kenya"`, or `"Uganda"` (or add a new `config_{Country}.py` file for another country). Country-specific parameters (CRS, base year, HREA thresholds, urban/rural occupancy, DHS variables, and appliance tables) are defined in:

- [config_Zambia.py](config_Zambia.py)
- [config_Kenya.py](config_Kenya.py)
- [config_Uganda.py](config_Uganda.py)

### 3. Download and place input datasets

Download the open-source input datasets listed below and place them in the expected folder structure matching [config.py](config.py) and `config_{Country}.py`.

### 4. Run preprocessing scripts

- [Buildings/HouseholdEnergyUse/read_DHS_hh_to_df.py](Buildings/HouseholdEnergyUse/read_DHS_hh_to_df.py): extracts DHS/MIS household survey variables (appliances, wealth index, cooking fuel, electricity access, sample weights) into `household_data_{Country}.csv`.
- [Buildings/HouseholdEnergyUse/read_DHS_services_to_df.py](Buildings/HouseholdEnergyUse/read_DHS_services_to_df.py): extracts DHS Individual Recode occupation shares into `employee_survey_women_{Country}.csv` and `employee_survey_men_{Country}.csv`.
- [Industry/USGS_extract_data.py](Industry/USGS_extract_data.py): extracts metallic mineral facility records from the USGS Africa GIS geodatabase *(for Zambia, adjust `DsgAttr07` for Nchanga Copper Smelter / Cobalt to `3000` as noted in `MemoOther`)*.
- *(Optional)* [Buildings/transform_nc_to_tiff.py](Buildings/transform_nc_to_tiff.py): crops the Falchetta et al. electrification tiers NetCDF dataset to the country extent.

### 5. Prepare census and appliance tables

- Place the census table in `Buildings/Data/Census/{Country}/` with columns: `region`, `HH_urban`, `HH_rural`, `size_HH_urban`, `size_HH_rural`, and `Share women` (set `PROVINCE_DATA_AVAILABLE = True` for sub-national census tables such as Zambia and Kenya, or `False` for a national fallback such as Uganda).
- Verify the country appliance consumption matrix in `Buildings/Data/appliance_energy_use_{Country}.csv` and matching `TIER` vector in `config_{Country}.py`.

### 6. Set hexagonal grid resolution

Set `HEX_SIZE` in `config_{Country}.py` (`5` for quick testing, `6` for coarse runs, `7` for full ~5.2 km² resolution).

### 7. Run the main workflow

Launch Jupyter Lab in the `edemos_env` environment and run [GeoDem.ipynb](GeoDem.ipynb) (which calls the hexagonal grid generator, [Buildings/building_demand.ipynb](Buildings/building_demand.ipynb), the industrial module [Industry/energy_per_site.py](Industry/energy_per_site.py), and exports `Outputs/total_electricity_consumption_{Country}.gpkg` and `Outputs/results_summary_{Country}.csv`):

```bash
conda activate edemos_env
jupyter lab
```

### 8. Calibrate parameters (for new countries)

Adjust country-specific parameters in `config_{Country}.py` as needed — in particular `THRESHOLD_ELEC_ACCESS_URBAN`, `THRESHOLD_ELEC_ACCESS_RURAL`, `CORRECTION_FACTOR_URBAN_HH_ACCESS`, `NB_OF_HH_PER_RES_BUILDING_URBAN`, and `ALIGN_URBAN_RURAL_TO_CENSUS` (enabled for Kenya to align dense agricultural highlands to county census urban/rural shares).

---

## Input datasets

1. **Administrative boundaries:** GADM v4.1 (`gadm41_{ISO}.gpkg`) [^1] → `Data/admin/`
2. **National energy balances:** UNSD Energy Balances (`UNSD+DF_UNData_EnergyBalance+1.0_{ISO}.csv`) [^2] → `Data/EnergyBalance/`
3. **Electricity grid network:** World Bank / EnergyData.info MV & HV lines [^3] → `Data/Grid/{Country}/`
4. **Building footprints & urban extent:** WorldPop peanutButter rasters (`*_buildings_*_count.tif`, `*_urban.tif`) [^4] → `Buildings/Data/WorldPop/`
5. **Settlement electrification likelihood:** High-Resolution Electricity Access (HREA, `*_set_lightscore_*.tif`) [^5] → `Buildings/Data/Lighting/`
6. **Relative Wealth Index (RWI):** Meta Data for Good (`{iso}_relative_wealth_index.csv`) [^6] → `Buildings/Data/WealthIndex/`
7. **Household & employment surveys:** DHS / MIS Household and Individual Recodes [^7] → `Buildings/Data/DHS/{Country}/`
8. **Population & housing census:** National census / household survey tables (ZamStats, KNBS, UBOS) [^8] → `Buildings/Data/Census/{Country}/`
9. **Mining & mineral facilities (industrial module):** USGS Africa Mineral Facilities GIS [^9] and USGS Minerals Yearbook [^10] → `Industry/Data/mines/`
10. *(Optional / validation)* Falchetta et al. SSA electrification tiers [^11] → `Buildings/Data/Falchetta_ElecAccess/`; World Bank WDI access indicators (`EG.ELC.ACCS.*`) → `Buildings/Data/WorldBank/`

---

## Directory structure

```text
EDeMOS/
├── config.py                                 # Active country dispatcher & shared column names
├── config_Zambia.py / config_Kenya.py / config_Uganda.py
├── GeoDem.ipynb                              # End-to-end orchestration notebook
├── basegridhex.py / create_hex.py / plotting.py / utils.py
├── Data/
│   ├── admin/                                # GADM v4.1 GeoPackages
│   ├── EnergyBalance/                        # UNSD Energy Balances CSVs
│   └── Grid/{Country}/                       # MV and HV transmission/distribution lines
├── Buildings/
│   ├── building_demand.ipynb                 # Residential + services workflow
│   ├── residential_hh_analysis.py            # Urban/rural status, grid proximity, access
│   ├── service_analysis.py                   # Top-down services allocation
│   ├── HouseholdEnergyUse/                   # DHS parsing, appliance energy, k-NN RWI link
│   └── Data/
│       ├── appliance_energy_use_{Country}.csv
│       ├── WorldPop/                         # Building footprint count & urban rasters
│       ├── Lighting/                         # HREA lightscore rasters
│       ├── WealthIndex/                      # Meta RWI CSVs
│       ├── DHS/{Country}/                    # DHS/MIS recodes & extracted CSVs
│       ├── Census/{Country}/                 # National / sub-national census CSVs
│       ├── Falchetta_ElecAccess/             # (Optional) Falchetta electrification tiers
│       └── WorldBank/                        # (Optional) World Bank access benchmarks
├── Industry/
│   ├── energy_per_site.py / USGS_extract_data.py / specified_energy.py
│   └── Data/mines/                           # USGS GIS geodatabase & Minerals Yearbook tables
└── Outputs/
    ├── metadata.md                           # Full 77-column attribute dictionary
    ├── total_electricity_consumption_{Country}.gpkg
    └── results_summary_{Country}.csv
```

---

## Cite this work

- **Methodology article:** Millot, A., Kerekeš, A., Korkovelos, A., Stringer, M., & Hawkes, A. (2026). Electricity demand mapping from open-source data for low- and middle-income countries. *Renewable and Sustainable Energy Transition*, 9, 100138. https://doi.org/10.1016/j.rset.2026.100138
- **Multi-country dataset (Zambia, Kenya, Uganda):** Millot, A., Kerekeš, A., Korkovelos, A., Stringer, M., Heredia Fonseca, R., & Hawkes, A. (2026). *High-resolution geospatial electricity demand dataset for Zambia, Kenya, and Uganda derived from open-source data (EDeMOS)*. Zenodo. https://doi.org/10.5281/zenodo.24723080
- **Code repository:** https://github.com/EnergySystemsModellingLab/EDeMOS

---

[^1]: GADM v4.1: https://gadm.org/download_country.html
[^2]: UNSD Energy Balances: https://data.un.org/SdmxBrowser/start
[^3]: World Bank / EnergyData.info electricity networks: https://energydata.info/
[^4]: Dooley, C.A., Leasure, D.R., Boo, G., & Tatem, A.J. (2021). *Gridded maps of building patterns throughout sub-Saharan Africa* (WorldPop peanutButter). https://doi.org/10.5258/SOTON/WP00712
[^5]: Min, B. et al. (2024). Lost in the dark: A survey of energy poverty from space. *Joule*, 8, 1982–1998. https://doi.org/10.1016/j.joule.2024.05.001 (Data: https://hrea.isr.umich.edu/data.html)
[^6]: Chi, G., Fang, H., Chatterjee, S., & Blumenstock, J.E. (2022). Microestimates of wealth for all low- and middle-income countries. *PNAS*, 119, e2113658119. https://data.humdata.org/dataset/relative-wealth-index
[^7]: The DHS Program: https://dhsprogram.com/data/available-datasets.cfm
[^8]: ZamStats (2022 Census), KNBS (2019 Kenya Population and Housing Census Vol. IV), UBOS (UNHS 2019/2020)
[^9]: Padilla, A.D. et al. (2021). *Compilation of Geospatial Data (GIS) for the Mineral Industries and Related Infrastructure of Africa*. USGS. https://doi.org/10.5066/P97EQWXP
[^10]: USGS Minerals Yearbook (Africa & Middle East): https://www.usgs.gov/centers/national-minerals-information-center/africa-and-middle-east
[^11]: Falchetta, G., Pachauri, S., Parkinson, S., & Byers, E. (2019). A high-resolution gridded dataset to assess electrification in sub-Saharan Africa. *Scientific Data*, 6, 110. https://doi.org/10.1038/s41597-019-0122-6
