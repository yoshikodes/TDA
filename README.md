# Topological data analysis of the Course-Skill Atlas

Mapper and persistent-homology analyses of university curricula, using the Course-Skill Atlas
ability profiles (2013-2017) and the O*NET 31.0 abilities file. Supporting code for the paper
*Mapping University Curriculum Skill-Space with Topological Data Analysis*.

## Layout

```
Course_Skill_Atlas_data/   raw atlas tables (read-only, never modified)
ONET_data/                 raw O*NET 31.0 release (read-only, never modified)
code/                      one script per analysis
results/                   everything the scripts produce
visualization/             standalone web page explaining the analysis
```

| Script | What it does | Writes to |
| --- | --- | --- |
| `code/placeholder_filter.py` | Drops the atlas placeholder profile (see below). Imported by the others. | — |
| `code/mapper.py` | Builds the Mapper network and its diagram. Also defines the shared ring layout and simplex shading. | `results/mapper/` |
| `code/bridge.py` | Bridge nodes by within-component betweenness. | `results/bridge/` |
| `code/career_radius.py` | Career flexibility of each node from O*NET neighbour-density radius curves. | `results/career/` |
| `code/academic_vs_career.py` | Academic versus career flexibility, repeated at eps 1.1, 1.2 and 1.3. | `results/academic_vs_career/` |
| `code/university_persistence.py` | Per-university H0 persistence diagrams and the distances between them. | `results/university_persistence/` |
| `code/university_orderings.py` | The persistence heatmaps under four different row orderings. | `results/university_persistence/figures/orderings/` |
| `code/node_info.py` | Adds a hover/click information panel to each Mapper page, in place. | the HTML pages themselves |

## The placeholder profile

The atlas assigns one constant ability profile to curricula whose syllabi matched no O*NET work
activity above its similarity threshold. Those records carry no curriculum-derived information, so
`placeholder_filter.py` treats them as missing and removes them before anything else runs. This
drops 3,974 of the 23,328 records in the window and leaves 19,354 profiles.

## Running

```bash
pip install -r requirements.txt
python code/mapper.py
python code/bridge.py
python code/career_radius.py
python code/academic_vs_career.py
python code/university_persistence.py
python code/university_orderings.py
python code/node_info.py        # last: it annotates the pages the others wrote
```

The scripts resolve paths from their own location, so they run from any working directory. A full
pass takes about three minutes. `node_info.py` skips pages that already carry a panel, so rerunning
it is safe.

Everything runs at DBSCAN eps 1.2. `DBSCAN_EPS_VALUES` at the top of `mapper.py` takes a list, so
adding values there reproduces the sweep that chose 1.2.

Reruns reproduce the figures and tables byte for byte. The one exception is the Plotly pages in
`results/academic_vs_career/html/`, which carry a random element id per render.

## The visualization

`visualization/index.html` is a standalone page that walks through the analysis with two
interactive diagrams, one for the Mapper construction and one for the per-university
filtration. It reads `visualization/data.js`, a snapshot of the results extracted from
`results/`, so the two files must be served from the same folder. Nothing in `code/`
writes them, so changing an analysis does not update the page.

## Data Sources and Licensing

Both datasets keep their own licenses. Those licenses cover the data and apply independently of
whatever license covers the code in this repository, which does not override them. The raw files in
`Course_Skill_Atlas_data/` and `ONET_data/` are never modified, and no raw data is redistributed
through `results/`.

### Course-Skill Atlas

Alireza Javadian Sabet, Sarah H. Bana, Renzhe Yu, and Morgan R. Frank,
[Course-Skill Atlas](https://doi.org/10.6084/m9.figshare.25632429.v7), figshare.
Licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

How this repository processes it, in `code/placeholder_filter.py` and the `load_filtered_data`
function shared by `code/mapper.py`, `code/bridge.py` and `code/career_radius.py`.

- Joins `institution_fos_year` to `abilities_scores` on `id`, giving one row per field of study per
  institution per year.
- Drops every row carrying the atlas placeholder ability vector (see *The placeholder profile*
  above), keeps the latest five years present in the data, 2013-2017, and keeps only rows built
  from at least 10 syllabi. 19,354 curricula remain.
- Standardizes each of the 52 abilities to zero mean and unit variance across those remaining rows.
  The Mapper lens, the DBSCAN clustering and the persistence point clouds all read the standardized
  values rather than the raw ones.
- For the persistence analysis, averages the standardized vectors within each institution and field
  to give one point per field per institution, then keeps the 69 institutions holding at least 30
  distinct field points (`code/university_persistence.py`).

### O*NET® 31.0 Database

This repository includes information from the
[O*NET 31.0 Database](https://www.onetcenter.org/database.html) by the U.S. Department of Labor,
Employment and Training Administration (USDOL/ETA). Used under the
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. O*NET® is a trademark of
USDOL/ETA.

Keith Li has modified all or some of this information. USDOL/ETA has not
approved, endorsed, or tested these modifications. The modifications are the processing steps
listed below; nothing from the database is redistributed here. See the
[official licensing guidance](https://www.onetcenter.org/license_db.html).

How this repository processes it, in the `load_onet_occupations` and `compute_radius_curves`
functions of `code/career_radius.py`.

- Reads `ONET_data/abilities.csv` and keeps only the Importance ratings (`Scale ID == "IM"`),
  checking that its 52 ability names match the atlas names exactly.
- Pivots to one row per O*NET-SOC code with 52 ability columns, averaging duplicate ratings, and
  drops any occupation with an incomplete profile. 910 occupations remain.
- Row-standardizes each occupation profile, subtracting its own mean and dividing by its own
  standard deviation across the 52 abilities, so that only the shape of the profile is compared.
  Mapper node centroids are row-standardized the same way, and the two sets are compared by cosine
  distance.
- Reads the broad SOC group of an occupation from the first two digits of its O*NET-SOC code.
