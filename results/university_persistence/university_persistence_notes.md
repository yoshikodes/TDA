# University persistence analysis: notes

- Records carrying the atlas placeholder ability profile are dropped first (see code/placeholder_filter.py).
  All outputs in this folder are recomputed from the raw Course-Skill Atlas files.
- Each university is a point cloud with one point per major (mean of globally standardized 52-ability vectors over
  the latest five years). ALL eligible universities are included: eligibility is at least 30 UNIQUE major
  points (identical major vectors count once), with no cap on the number of universities.
- Euclidean point metric measures absolute standardized skill-vector difference between majors.
- Angular/cosine point metric (arccos of clipped cosine similarity, divided by pi) measures relative
  ability-profile shape, ignoring vector magnitude.
- Wasserstein-2 is the main diagram-comparison metric. Wasserstein-1 and bottleneck are supporting metrics.
  All three use the L-infinity ground metric with diagonal projection, and infinite H0 points are removed first.
- H0 tracks connected components: an H0 bar records the scale at which two groups of majors merge, and H0 is
  easier to interpret than H1.
- Long H0 bars mean some majors/groups stay separated until larger scale. The longest-merge table
  (tables/university_longest_H0_merges.csv) lists the MST edges behind the longest H0 separations.
- H1 should only be interpreted if features have meaningful persistence; many H1 bars here are short.
- A persistence-diagram point is a topological feature, not one major. An H0 point corresponds to a merge between
  two clusters of majors; the merge table names the two majors joined by that MST edge, not a single major.
- Identical major vectors at the same university collapse to zero-length H0 bars, which ripser omits; the summary
  table includes number_of_unique_major_points alongside number_of_major_points for this reason.
- Individual persistence diagrams for every eligible university are in individual_diagrams/<metric>/.
- MDS plots are 2-D summaries with artificial axes; the Kruskal stress-1 value in each title measures distortion.
  Read pairwise relations from the heatmaps and distance matrices.
