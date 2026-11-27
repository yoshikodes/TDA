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
