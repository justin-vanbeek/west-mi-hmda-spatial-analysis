# west-mi-hmda-spatial-disparities
CIS 635 Spatial Data Science — 2025 West Michigan HMDA mortgage pricing &amp; lending disparity analysis

## Data Acquisition & Reproducibility

Raw HMDA Loan Application Register (LAR) files exceed GitHub's 100 MB file-size limit and are excluded via `.gitignore`. To reproduce the analysis locally:

1. **HMDA LAR Data (2025 Michigan):**
   * Go to the [FFIEC HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/data/2025?category=states&items=MI).
   * Select **Year:** `2025` and **Geography (State):** `Michigan (MI)`.
   * Click **Download Dataset** (CSV format).
   * Save the downloaded file to `data/raw/2025_MI_hmda.csv`.

2. **U.S. Census ACS 5-Year & TIGER/Line Tracts:**
   * Tract-level demographic variables (`B15003`, `B19013`, `B19113`, `B03002`) are fetched automatically via the Census API in the preprocessing notebook (a free [Census API key](https://api.census.gov/data/key_signup.html) is recommended).
   * Michigan Census Tract shapefiles are sourced from [U.S. Census TIGER/Line Shapefiles](https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html) (`tl_2022_26_tract.zip` placed in `data/raw/`).

* * **U.S. Census ACS 5-Year API Key:** Re-running the tract-level ACS data pull in `01_data_prep.ipynb` requires a free [U.S. Census Data API key](https://api.census.gov/data/key_signup.html). In Google Colab, add it via the **Secrets** sidebar as `CENSUS_API_KEY` (with notebook access enabled). *(Note: The pre-fetched tract table is already saved in `data/processed/west_mi_tract_demographics_master.csv` so `02_analysis_and_maps.ipynb` can be run without a key.)*

3. **Execution Order:**
   * Install dependencies: `pip install -r requirements.txt`
   * Run the preprocessing notebook to filter to the 10 West Michigan counties, standardize 11-digit `GEOID` strings, and write the processed Parquet file to `data/processed/`.
   * Run the analysis and visualization notebooks to regenerate all tables and maps in `outputs/`.
  
   
