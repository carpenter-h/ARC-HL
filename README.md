# ARC-HL · Heuristic learning for ARC-AGI

ARC-AGI-1 synthesizes programs from demonstration pairs.

| Benchmark | Current result | What was measured |
| --- | ---: | --- |
| [ARC-AGI-1 training](arc_heuristic/results.csv) | **249 / 300 puzzles** | 83.00% with one prediction per input |
| ARC-AGI-1 validation | **63 / 100 puzzles** | 63.00% with only aggregate feedback |

[Run the benchmarks and checks](REPRODUCE.md) · [Read the grid solver](arc_heuristic/solver.py) · [Read about ARC-AGI-3](arc3/README.md)

## ARC-AGI-1 · Program synthesis

The previous solver reached 400/400 on the training set after extensive task-specific development. This rewrite replaces that registry with [pure primitives](arc_heuristic/dsl.py) and a [bounded search](arc_heuristic/solver.py). It imports no previous solver, saved program, task identifier or scorecard. The goal is 90 exact solves on the fixed 100-puzzle validation set. The current solver has 24 primitives. Each appears in at least three distinct exact training solutions.

- Grid operations include orientation, windowing, cropping, joining, shifting and resampling. The search can infer a different period or magnification for each axis. It can also infer the largest square block size that preserves a cropped region’s color boundaries and sample one cell per block. It can sample reflected coordinates, extend the edge of a grid or choose the most frequent color in each region. Regions can come from evenly sized bins or from connected runs of occupied rows and columns. If every demonstration has as many connected foreground regions as output cells, the search can count occurrences of the rarest color per region. It assigns each foreground pixel its region’s count and takes the most common count in each bin.
- Objects are collections of pixel coordinates grouped by color, connectivity or foreground membership. One bounding box can span disconnected objects of different colors. The search can filter them, compare their sizes, count translated copies of a shape, select its first occurrence, count contacts and rank colors within each object. It compares an object’s area with both its bounding rectangle and its smallest enclosing axis-aligned square. A solid 2 × 4 block fills its rectangle and half its square. It can count boundary cells by their number of neighbors and detect contact with an enclosed region. A foreground cell counts as a turn when it has one horizontal and one vertical foreground neighbor. The search can count turns per region and select all regions tied for the most occurrences of the least frequent grid color. To select a reference point, it can test whether an object looks the same after a half turn or reflection across a horizontal, vertical or diagonal axis. It measures symmetry relative to the object’s own bounding box.
- Masks describe comparisons, distances and spatial relations. For each pixel the search can test the exact distance to the nearest foreground cell. For individual colors it tests only adjacency, with or without diagonals. The solver can match cells by position within an object, along a diagonal, across a reflection or within a repeating pattern. It can combine visibility tests along both axes and restrict neighbor counts to directions that satisfy a visibility test. Along a diagonal, the search can test the neighborhood of the first occupied cell it sees. It checks whether a diagonal neighbor is occupied and both corresponding axial neighbors are empty, or the reverse. The two axial neighbors can face toward or away from the observer. It fills missing cells when the observed colors agree. Conditional programs can choose colors or copy from other expressions at each pixel. For multicolor grids, the search can apply one rule in all four cardinal directions and use masks to select which visible colors to paint.

Components with the same shape share an identifier regardless of location or color. A reflection can change the identifier. The search can select colors that occupy a single connected component and use their values to color matching shapes elsewhere. When those colors disagree, the group supplies no common value. For crops, the search tries cheaper measurements first before discarding duplicate masks on the demonstrations.

A group can also be the intersection of two partitions. For example, the search can group cells in the same row whose columns share a dominant color. It can infer those dominant colors from the whole grid or from the rows with the most foreground cells. The same operation works with rows and columns exchanged. The search only uses a prediction from these groups if it matches every demonstration.

Each cell also has a distance from the centroid of its group. The solver averages the row and column coordinates separately and rounds the Manhattan distance down to a whole number of cells. Among enclosed background cells, it can select all cells tied for the smallest distance and count them along each row and column. This lets a shared rule locate the centers of several rectangles even when their side lengths differ.

In a second search pass, the solver can group cells by the nearest occurrence of a candidate background color. The nearest point is found by Manhattan distance, with ties broken in reading order. The solver can then copy the least frequent other color in each group. Groups with no other color retain their original values.

For each color, the search can select connected regions or the bounding box of all occurrences of that color. It can treat that color as unknown and find translations or quarter turns where all other cells in the region match. For translations, the search can try integer magnifications up to 6×. It tries larger scales first. At each scale it gives priority to regions with more observed cells. Once a region matches, those observations are reserved for that color. The search paints only changes to the original grid. It can then crop the result to the bounding box of a selected input color, including the most frequent color. Known cells must lie inside the grid. Projected cells outside the grid are discarded.

A mask can move by a fixed displacement, by its own height or width, or by the gap to another mask. The gap is measured separately on each axis between the masks’ bounding boxes. Touching or overlapping intervals have a gap of zero. A shift by a layer’s height or width must explain every demonstration layer before the search uses it.

The shift operation can also move cells independently. Given a reference point for each cell, it scales the row and column displacements to that point. A factor of one moves a cell onto the reference point. Two reflects it across the point. The second search pass tries reflection using the nearest occurrence of a candidate background color as the reference and the most frequent color as the fill. Cells that move outside the grid are discarded.

Search evaluates expressions in batches. Demonstrations determine fit and parameter values. Query inputs must support the same operations. Grid candidates with identical demonstration values and the same predicted dimensions share a search state. The solver infers dimensions from observed shapes, object counts and runs of occupied rows or columns, works backward through joins, and searches over aligned expressions with a bounded beam, decision trees and decision lists.

The first search pass can copy the nearest foreground color, breaking ties in reading order. A second pass can leave tied cells unchanged and test whether a distance is even or odd. It tries Manhattan and Chebyshev distances. For copying colors it can also prioritize the nearest occupied row or the nearest occupied column. Giving one axis a weight of 30 ensures that a single step along it outweighs any displacement on the other axis in a grid of at most 30 × 30. To infer a reflection axis, each occupied line votes for the midpoint of its outermost selected cells. The most frequent midpoint wins. The search can also measure repetition outward from the intersection of two inferred axes. It uses the larger absolute displacement in half-cell units, with a period of one less than the longer side of the foreground bounding box and a minimum period of one.

For quarter turns, each pair of observed cells of the same color votes for the center that rotates one onto the other. The solver groups cells related by quarter turns about the winning center, which may lie between pixels. If all observed colors in a group agree, the search can copy that color into missing cells or paint the recovered positions with a color inferred from the demonstrations.

When ranking programs that fit every demonstration, the solver counts distinct input and output color pairs at corresponding positions, including colors that stayed the same. For grids of different sizes it counts distinct output colors instead. If the demonstrations all have the same count and a candidate prediction breaks that pattern, the search adds six to that candidate’s cost. It uses only the query input and the candidate’s own prediction for this comparison.

For outputs of a different size, the solver also tries assigning colors by frequency rank and position. It can compare an output coordinate against the frequency at that rank, or count how many input rows or columns have a given number of foreground pixels. It can put output cells in reading order or reverse the columns within each row. It can resample square regions from either end of a rectangle using their own dimensions and reflect aligned regions independently. It scores candidate crops by demonstration error and combines promising crops with color and count expressions.

For a smaller output of fixed size, the solver can search for translations of connected foreground objects. It tests up to 10,000 combinations and rejects overlaps where two colors disagree. It scores each occupied cell by one plus its squared distance from the canvas center in half-cell units. This favors layouts that spread the objects out. The solver accepts this arrangement only when it reproduces every demonstration.

For outputs of the same size, the solver can learn a rule that reads earlier output cells. The first background choice permits shifts of one or two cells and lines of sight along the two axes and their shared diagonal. For other backgrounds, the solver also tries shifts of up to five cells and both diagonals from an earlier row or column. For any background, a scan can compete if the conditional search fails or its best program costs more than eight operations.

To see why the wider scan terminates, number rows and columns from the starting corner. In a row scan, each dependency decreases twice the row number plus the column number. Even a diagonal step to the previous row and next column decreases this sum by one. A column scan exchanges the weights. Starting from the inputs, twice the sum of height and width passes therefore suffices for all predictions. The same rule runs on the demonstration inputs and the query inputs.

The search tries edge membership before absolute coordinates. It can compare coordinates from any edge and give equal weight to changed and unchanged cells. It can learn one shared predicate across color layers, copy a layer directly or use the other colors as a mask. When refining an exact fit, it preserves the inferred output dimensions. When output dimensions are unchanged, the solver can align each input along the axis with fewer color changes, learn a program on the aligned examples and restore each query’s original orientation.

If the solver has no exact fit for outputs of unchanged size, it can try all eight rotations and reflections of each input. It counts cells that differ from the most frequent color. It chooses the orientation with the most such cells along the top edge, breaking ties by the left edge. If the chosen orientation varies across grids, the solver aligns the demonstrations, tries both scan widths and reverses the alignment on each prediction.

During either alignment search, the solver can also treat the least frequent color in each grid as background when every input contains at least three colors. This lets the search isolate sparse marks even when they change color between demonstrations. On two-color grids the two frequency choices produce complementary masks.

The solver can rerun the full search on a larger set of examples. It includes each original demonstration, a quarter turn of the pair and a transposed version. It does this for complex exact fits on grids of the same size and for exact fits that use a window to change size. All transformed pairs must match. The original query inputs keep their order and orientation. When a window changes the grid size, the search allows two extra operations to replace its row and column positions with a spatial rule. In this case it rejects replacement programs that use a lookup or conditional branch. For unchanged dimensions, the replacement may cost up to 1.5 times as much as the original program.

For expensive exact fits, the solver can leave out one demonstration at a time and adopt a shorter program if it correctly predicts every original demonstration, including the omitted one. If multiple demonstrations share an output grid, the search can treat the distinct outputs as labels. It accepts a lookup only when a single measurement gives a one-to-one mapping between observed values and labels and every query value was seen in the demonstrations. A partial fit can supply a prediction if no exact program is found. Color labels are canonicalized by encounter order and inverted after prediction.

### Validation history

The benchmark uses only `data/training`. The [scorer](arc_heuristic/run.py) sorts the 400 file names, shuffles with `Random(2026)` and locks the order with a digest. The first 300 puzzles are used for development and primitive pruning. The last 100 are reserved for validation. A puzzle counts only if every query grid matches exactly. The solver receives demonstration pairs and query inputs. Validation workers return only aggregate totals.

Earlier experiments used all 400 training puzzles and a separate public evaluation set. The 100 validation puzzles therefore contributed to earlier development. Since this split was fixed, only aggregate validation feedback has been used. Private test performance is unknown.

Depth is the longest path of primitive calls in the chosen expression, averaged over solved puzzles. A scan counts its rule once, independent of how many passes a grid needs. Reuse is the mean number of distinct puzzles solved per primitive, counting a puzzle once per primitive and requiring exact demonstration and query outputs. The training scorecard and tests enforce at least three such uses for each retained primitive. Each pair in the table shows training first and blind validation second.

| Iteration | Accuracy | Mean depth | Mean reuse |
| ---: | ---: | ---: | ---: |
| 1 | 34.00% / 40.00% | 4.50 / 3.92 | 17.67 / 6.08 |
| 2 | 34.00% / 40.00% | 4.49 / 3.95 | 17.12 / 5.84 |
| 3 | 34.67% / 41.00% | 4.56 / 3.95 | 18.04 / 6.50 |
| 4 | 35.67% / 41.00% | 4.64 / 3.95 | 17.92 / 6.24 |
| 5 | 35.67% / 40.00% | 4.63 / 3.95 | 18.08 / 5.85 |
| 6 | 35.67% / 41.00% | 4.62 / 3.93 | 17.76 / 6.16 |
| 7 | 36.00% / 45.00% | 4.65 / 4.09 | 18.88 / 7.00 |
| 8 | 36.00% / 45.00% | 4.65 / 4.09 | 18.88 / 7.00 |
| 9 | 35.67% / 45.00% | 4.62 / 4.09 | 18.96 / 7.00 |
| 10 | 36.67% / 46.00% | 4.66 / 4.02 | 19.40 / 7.04 |
| 11 | 36.33% / 45.00% | 4.46 / 4.02 | 17.80 / 6.72 |
| 12 | 37.00% / 46.00% | 4.64 / 4.04 | 19.48 / 7.08 |
| 13 | 37.67% / 46.00% | 4.67 / 4.04 | 20.04 / 7.08 |
| 14 | 38.00% / 46.00% | 4.70 / 4.04 | 20.40 / 7.08 |
| 15 | 37.67% / 46.00% | 4.71 / 4.04 | 20.16 / 7.08 |
| 16 | 38.00% / 46.00% | 4.70 / 4.04 | 20.40 / 7.08 |
| 17 | 39.00% / 44.00% | 4.74 / 4.23 | 21.28 / 7.00 |
| 18 | 39.33% / 43.00% | 4.79 / 4.12 | 21.44 / 6.80 |
| 19 | 39.00% / 46.00% | 4.70 / 4.04 | 20.48 / 7.04 |
| 20 | 39.67% / 45.00% | 4.75 / 4.02 | 21.40 / 6.80 |
| 21 | 39.33% / 46.00% | 4.69 / 4.04 | 20.72 / 7.04 |
| 22 | 40.33% / 45.00% | 4.62 / 4.00 | 20.68 / 6.76 |
| 23 | 41.33% / 46.00% | 4.65 / 4.07 | 21.64 / 7.04 |
| 24 | 41.33% / 49.00% | 4.48 / 4.00 | 20.64 / 7.48 |
| 25 | 43.00% / 49.00% | 4.54 / 4.00 | 21.80 / 7.48 |
| 26 | 43.67% / 48.00% | 4.61 / 4.08 | 22.24 / 7.44 |
| 27 | 43.67% / 49.00% | 4.52 / 4.04 | 22.12 / 7.40 |
| 28 | 44.33% / 49.00% | 4.48 / 4.04 | 22.28 / 7.40 |
| 29 | 44.67% / 49.00% | 4.49 / 4.02 | 22.60 / 7.40 |
| 30 | 44.67% / 49.00% | 4.49 / 4.02 | 22.60 / 7.40 |
| 31 | 45.00% / 50.00% | 4.50 / 4.04 | 22.84 / 7.64 |
| 32 | 45.67% / 51.00% | 4.51 / 4.06 | 23.44 / 7.88 |
| 33 | 46.00% / 51.00% | 4.54 / 4.04 | 23.96 / 8.00 |
| 34 | 46.33% / 51.00% | 4.54 / 4.04 | 24.32 / 8.00 |
| 35 | 47.00% / 51.00% | 4.52 / 4.04 | 24.48 / 8.00 |
| 36 | 47.33% / 51.00% | 4.54 / 4.04 | 24.84 / 8.00 |
| 37 | 48.00% / 51.00% | 4.53 / 4.04 | 26.29 / 8.25 |
| 38 | 48.67% / 51.00% | 4.56 / 4.04 | 26.71 / 8.25 |
| 39 | 50.00% / 51.00% | 4.60 / 4.04 | 27.62 / 8.25 |
| 40 | 50.67% / 51.00% | 4.57 / 3.94 | 27.83 / 8.25 |
| 41 | 51.67% / 51.00% | 4.60 / 3.94 | 28.54 / 8.25 |
| 42 | 53.00% / 51.00% | 4.62 / 3.96 | 29.62 / 8.38 |
| 43 | 54.00% / 50.00% | 4.60 / 3.94 | 28.68 / 7.80 |
| 44 | 53.33% / 50.00% | 4.65 / 3.98 | 29.67 / 8.04 |
| 45 | 54.33% / 51.00% | 4.65 / 3.96 | 30.54 / 8.38 |
| 46 | 56.00% / 51.00% | 4.70 / 4.08 | 31.12 / 8.38 |
| 47 | 56.67% / 51.00% | 4.66 / 4.08 | 31.38 / 8.33 |
| 48 | 57.67% / 51.00% | 4.71 / 4.08 | 31.75 / 8.33 |
| 49 | 58.00% / 53.00% | 4.71 / 4.08 | 31.88 / 8.75 |
| 50 | 58.67% / 53.00% | 4.78 / 4.08 | 32.33 / 8.75 |
| 51 | 58.67% / 53.00% | 4.77 / 4.08 | 32.17 / 8.75 |
| 52 | 58.67% / 53.00% | 4.77 / 4.08 | 32.17 / 8.75 |
| 53 | 59.67% / 53.00% | 4.78 / 4.08 | 32.83 / 8.75 |
| 54 | 60.33% / 53.00% | 4.83 / 4.08 | 33.42 / 8.75 |
| 55 | 61.33% / 53.00% | 4.82 / 4.08 | 33.96 / 8.75 |
| 56 | 62.00% / 53.00% | 4.80 / 4.09 | 34.08 / 8.75 |
| 57 | 62.67% / 53.00% | 4.83 / 4.09 | 34.71 / 8.75 |
| 58 | 63.33% / 52.00% | 4.84 / 4.02 | 35.12 / 8.38 |
| 59 | 63.67% / 53.00% | 4.79 / 4.09 | 35.00 / 8.75 |
| 60 | 64.67% / 53.00% | 4.81 / 4.21 | 35.83 / 9.04 |
| 61 | 65.33% / 52.00% | 4.82 / 4.13 | 36.21 / 8.67 |
| 62 | 65.67% / 53.00% | 4.84 / 4.21 | 36.33 / 8.96 |
| 63 | 66.33% / 54.00% | 4.89 / 4.26 | 37.04 / 9.17 |
| 64 | 67.00% / 54.00% | 4.88 / 4.15 | 37.42 / 9.00 |
| 65 | 68.00% / 55.00% | 4.86 / 4.15 | 37.71 / 9.08 |
| 66 | 69.00% / 55.00% | 4.83 / 4.18 | 38.33 / 9.21 |
| 67 | 69.00% / 55.00% | 4.95 / 4.25 | 38.75 / 9.04 |
| 68 | 69.33% / 55.00% | 4.83 / 4.18 | 38.58 / 9.21 |
| 69 | 69.33% / 55.00% | 4.91 / 4.18 | 37.48 / 8.84 |
| 70 | 69.33% / 55.00% | 4.78 / 4.18 | 36.44 / 8.68 |
| 71 | 69.67% / 55.00% | 4.83 / 4.18 | 38.75 / 9.21 |
| 72 | 70.00% / 56.00% | 4.85 / 4.30 | 39.08 / 9.58 |
| 73 | 71.00% / 56.00% | 4.84 / 4.30 | 38.00 / 9.20 |
| 74 | 71.00% / 56.00% | 4.95 / 4.38 | 40.00 / 9.42 |
| 75 | 70.67% / 58.00% | 4.88 / 4.36 | 39.79 / 9.96 |
| 76 | 71.00% / 58.00% | 4.87 / 4.36 | 39.92 / 9.96 |
| 77 | 71.33% / 58.00% | 4.87 / 4.36 | 40.08 / 9.92 |
| 78 | 70.67% / 58.00% | 4.86 / 4.31 | 39.75 / 9.83 |
| 79 | 71.33% / 58.00% | 4.88 / 4.36 | 40.12 / 9.96 |
| 80 | 71.00% / 58.00% | 4.89 / 4.36 | 39.96 / 9.96 |
| 81 | 71.33% / 58.00% | 4.88 / 4.36 | 40.08 / 9.96 |
| 82 | 70.33% / 58.00% | 4.86 / 4.36 | 39.50 / 9.96 |
| 83 | 70.33% / 57.00% | 4.86 / 4.33 | 39.42 / 9.42 |
| 84 | 70.33% / 60.00% | 4.87 / 4.53 | 39.71 / 10.67 |
| 85 | 70.33% / 60.00% | 4.87 / 4.53 | 39.71 / 10.67 |
| 86 | 70.33% / 59.00% | 4.86 / 4.49 | 39.46 / 10.46 |
| 87 | 70.67% / 60.00% | 4.87 / 4.53 | 39.79 / 10.67 |
| 88 | 70.67% / 60.00% | 4.86 / 4.53 | 39.88 / 10.67 |
| 89 | 70.00% / 60.00% | 4.80 / 4.53 | 38.92 / 10.67 |
| 90 | 70.33% / 60.00% | 4.87 / 4.53 | 39.58 / 10.67 |
| 91 | 71.00% / 60.00% | 4.88 / 4.53 | 40.17 / 10.67 |
| 92 | 71.33% / 60.00% | 4.90 / 4.53 | 40.29 / 10.71 |
| 93 | 70.67% / 61.00% | 4.81 / 4.61 | 39.33 / 11.08 |
| 94 | 71.33% / 61.00% | 4.83 / 4.66 | 40.17 / 11.08 |
| 95 | 71.67% / 60.00% | 4.86 / 4.53 | 40.46 / 10.67 |
| 96 | 71.33% / 60.00% | 4.81 / 4.62 | 39.92 / 10.88 |
| 97 | 72.00% / 61.00% | 4.84 / 4.57 | 40.75 / 11.08 |
| 98 | 72.33% / 61.00% | 4.85 / 4.66 | 40.83 / 11.08 |
| 99 | 69.00% / 61.00% | 4.59 / 4.46 | 37.38 / 10.75 |
| 100 | 72.67% / 61.00% | 4.85 / 4.66 | 41.04 / 11.08 |
| 101 | 70.00% / 59.00% | 4.78 / 4.59 | 38.92 / 10.67 |
| 102 | 71.33% / 61.00% | 4.85 / 4.64 | 40.08 / 11.08 |
| 103 | 72.33% / 61.00% | 4.85 / 4.66 | 40.83 / 11.08 |
| 104 | 73.00% / 61.00% | 4.88 / 4.66 | 41.38 / 11.08 |
| 105 | 72.67% / 60.00% | 4.90 / 4.60 | 41.12 / 10.83 |
| 106 | 73.00% / 61.00% | 4.88 / 4.66 | 41.38 / 11.08 |
| 107 | 74.00% / 61.00% | 5.00 / 4.72 | 42.42 / 11.21 |
| 108 | 74.33% / 60.00% | 4.98 / 4.67 | 42.58 / 10.83 |
| 109 | 74.67% / 60.00% | 4.97 / 4.60 | 42.88 / 10.71 |
| 110 | 74.67% / 61.00% | 5.00 / 4.66 | 43.00 / 11.08 |
| 111 | 74.67% / 61.00% | 4.97 / 4.66 | 43.04 / 11.08 |
| 112 | 75.00% / 61.00% | 5.00 / 4.66 | 43.38 / 11.08 |
| 113 | 75.67% / 61.00% | 5.02 / 4.67 | 43.83 / 11.12 |
| 114 | 76.00% / 60.00% | 5.02 / 4.63 | 44.12 / 10.88 |
| 115 | 76.00% / 61.00% | 5.03 / 4.67 | 44.12 / 11.12 |
| 116 | 75.67% / 61.00% | 5.05 / 4.66 | 43.96 / 11.04 |
| 117 | 76.00% / 61.00% | 5.02 / 4.67 | 44.04 / 11.12 |
| 118 | 76.67% / 61.00% | 5.04 / 4.67 | 44.62 / 11.12 |
| 119 | 76.33% / 60.00% | 5.07 / 4.68 | 44.50 / 10.67 |
| 120 | 76.67% / 61.00% | 5.05 / 4.67 | 44.62 / 11.12 |
| 121 | 75.67% / 60.00% | 5.00 / 4.57 | 43.71 / 10.75 |
| 122 | 76.33% / 61.00% | 5.03 / 4.67 | 44.29 / 11.12 |
| 123 | 77.00% / 61.00% | 5.04 / 4.67 | 44.83 / 11.12 |
| 124 | 77.33% / 61.00% | 5.05 / 4.67 | 45.08 / 11.12 |
| 125 | 77.67% / 61.00% | 5.05 / 4.67 | 45.29 / 11.12 |
| 126 | 78.00% / 61.00% | 5.00 / 4.61 | 45.42 / 10.96 |
| 127 | 78.00% / 61.00% | 5.04 / 4.61 | 45.38 / 10.96 |
| 128 | 78.33% / 61.00% | 5.04 / 4.61 | 45.58 / 10.96 |
| 129 | 78.33% / 61.00% | 5.04 / 4.61 | 45.58 / 10.96 |
| 130 | 78.67% / 59.00% | 5.03 / 4.47 | 45.67 / 10.29 |
| 131 | 78.33% / 59.00% | 5.01 / 4.49 | 45.25 / 10.12 |
| 132 | 77.67% / 60.00% | 5.03 / 4.58 | 45.04 / 10.75 |
| 133 | 78.67% / 61.00% | 5.03 / 4.61 | 45.67 / 10.96 |
| 134 | 78.67% / 59.00% | 5.02 / 4.46 | 45.46 / 10.33 |
| 135 | 78.67% / 62.00% | 5.01 / 4.63 | 45.50 / 11.12 |
| 136 | 79.00% / 62.00% | 5.02 / 4.65 | 45.92 / 11.33 |
| 137 | 79.00% / 63.00% | 5.01 / 4.67 | 45.75 / 11.50 |
| 138 | 78.33% / 63.00% | 5.02 / 4.67 | 45.46 / 11.58 |
| 139 | 79.00% / 62.00% | 5.01 / 4.63 | 45.71 / 11.12 |
| 140 | 79.00% / 63.00% | 4.96 / 4.67 | 45.25 / 11.50 |
| 141 | 79.33% / 63.00% | 5.03 / 4.67 | 46.08 / 11.50 |
| 142 | 79.33% / 63.00% | 5.04 / 4.67 | 46.04 / 11.50 |
| 143 | 79.33% / 62.00% | 5.01 / 4.63 | 45.96 / 11.29 |
| 144 | 79.67% / 62.00% | 5.04 / 4.63 | 46.25 / 11.29 |
| 145 | 79.67% / 63.00% | 5.04 / 4.67 | 46.25 / 11.50 |
| 146 | 79.33% / 61.00% | 5.01 / 4.59 | 45.67 / 11.04 |
| 147 | 79.67% / 63.00% | 5.04 / 4.67 | 46.25 / 11.50 |
| 148 | 79.33% / 63.00% | 4.99 / 4.63 | 45.83 / 11.50 |
| 149 | 80.00% / 63.00% | 5.04 / 4.65 | 46.29 / 11.50 |
| 150 | 80.33% / 63.00% | 5.04 / 4.65 | 46.42 / 11.50 |
| 151 | 80.33% / 61.00% | 5.03 / 4.57 | 46.42 / 11.00 |
| 152 | 80.67% / 62.00% | 5.05 / 4.61 | 46.58 / 11.21 |
| 153 | 80.67% / 63.00% | 5.04 / 4.65 | 46.58 / 11.50 |
| 154 | 79.67% / 63.00% | 4.97 / 4.56 | 45.33 / 11.29 |
| 155 | 80.67% / 63.00% | 5.05 / 4.65 | 46.62 / 11.50 |
| 156 | 80.33% / 62.00% | 5.06 / 4.63 | 46.50 / 11.33 |
| 157 | 80.67% / 63.00% | 5.05 / 4.65 | 46.62 / 11.50 |
| 158 | 79.67% / 62.00% | 5.01 / 4.66 | 45.71 / 11.25 |
| 159 | 81.00% / 63.00% | 5.04 / 4.67 | 46.67 / 11.46 |
| 160 | 79.67% / 61.00% | 5.01 / 4.57 | 45.96 / 10.79 |
| 161 | 80.00% / 62.00% | 5.02 / 4.60 | 46.04 / 10.96 |
| 162 | 81.00% / 63.00% | 5.05 / 4.67 | 46.71 / 11.46 |
| 163 | 81.00% / 63.00% | 5.07 / 4.65 | 46.83 / 11.50 |
| 164 | 81.00% / 63.00% | 5.03 / 4.60 | 46.08 / 11.08 |
| 165 | 81.33% / 63.00% | 5.04 / 4.60 | 46.33 / 11.08 |
| 166 | 81.33% / 63.00% | 5.05 / 4.67 | 46.92 / 11.46 |
| 167 | 81.67% / 63.00% | 5.05 / 4.67 | 47.21 / 11.46 |
| 168 | 81.33% / 62.00% | 5.05 / 4.61 | 46.96 / 11.04 |
| 169 | 81.67% / 63.00% | 5.06 / 4.67 | 47.25 / 11.46 |
| 170 | 82.00% / 63.00% | 5.07 / 4.67 | 47.58 / 11.46 |
| 171 | 82.00% / 63.00% | 5.07 / 4.67 | 47.58 / 11.46 |
| 172 | 82.00% / 62.00% | 5.04 / 4.65 | 47.42 / 11.21 |
| 173 | 82.33% / 62.00% | 5.06 / 4.63 | 47.79 / 11.17 |
| 174 | 82.33% / 63.00% | 5.06 / 4.67 | 47.75 / 11.46 |
| 175 | 83.00% / 63.00% | 5.10 / 4.67 | 48.54 / 11.46 |

Iteration 175 is the retained build. Its 24 primitives solved 63 of the 100 validation puzzles, 27 short of the 90/100 target. Each primitive appears in at least six exact training solutions.

Iterations 76–82 tied iteration 75 at 58/100. They tested neighbor counts for crop selection, color pair frequencies, visibility, counts within regions and orientation by color changes along the edges. Grouping by both position and color in iteration 83 scored 57/100.

Running the full search on transformed pairs raised validation accuracy to 60/100 in iteration 84. Iteration 85 tied that result and passed a new transfer test where the demonstrations place an object at a fixed position and the queries move it. Iteration 86 adjusted the cost allowance and reran the transformation check during leave-one-out search. It scored 59/100. Iteration 87 restored the previous cost allowance and extended the leave-one-out search to two-example puzzles. The extra search gained one training solve and tied iteration 85 on all three validation metrics. Iteration 85 avoids the extra search.

Iterations 88 and 89 tested shifts by occupied cell counts and by the offset to a reference object. Both tied iteration 85 on validation. A training-only experiment that restricted every numeric comparison to small values broke two transfer tests. Iteration 90 instead restricted distance tests in the pixel feature bank to adjacency, gaining two training solves and losing two others. Iteration 91 restored exact distances to the foreground as a whole. It retained both gains, recovered both losses and tied iteration 85 on all validation metrics. The narrower set of color comparisons needs no additional search passes.

Iteration 92 added a cost for each bit beyond the first two in a numerical comparison constant. It gained one training solve and increased validation reuse slightly. Iteration 91 retained the same validation accuracy and depth without an extra cost parameter.

Iteration 93 introduced tie handling, distance parity and a period inferred from the foreground bounds. Validation rose to 61/100. Iteration 94 kept that score and recovered two training solves by offering these features in the second search pass. Restricting the inferred period test to remainder zero in iteration 95 added one training solve and lost one validation solve. Iteration 96 allowed distance along a single axis. It tied iteration 94 on training and scored 60/100 on validation.

Iteration 97 combined axis and region counts in one primitive and introduced a spatial matching operation. The search learned to use it in three exact training solutions. Moving constant-color outputs into the general ranking step lost one training solve. Validation stayed at 61/100.

Iteration 98 kept searching after a window fit the demonstrations, allowing a shorter program to replace it. It recovered the lost training solve and tied iteration 94 on all three validation metrics.

Iteration 99 sorted features by cost before eliminating duplicate predicates and limited the cost increase after augmentation to two operations. The programs were shallower. Validation tied iteration 98 and training lost ten solves.

Iteration 100 restored iteration 98’s ranking, added reflected matches and allowed multiple unknown colors when the same set was written in every demonstration. It added one training solve and tied iteration 98 on all three validation metrics. Iteration 98 keeps the smaller search space.

Iteration 101 tested the two-operation limit from iteration 99 with the original feature order. It lost seven training solves and two validation solves relative to iteration 98.

Iteration 102 replaced region matching and the search over reflection centers derived from object bounds with a search over nearby centers. Each candidate scored one point for every observed cell that mapped to the same color. This gained three training solves and lost six. Validation accuracy stayed at 61/100.

Iteration 103 restored the reflection centers derived from object bounds alongside those inferred from color agreement. It recovered three training solves and tied iteration 98 on all six metrics.

Iteration 104 returned to iteration 98’s primitives and added two ways to combine them. It counted turns within connected regions and selected regions containing the most occurrences of the least frequent color. It gained two training solves and tied iteration 98 on validation.

Iteration 105 tried turn counts before all other region comparisons. It passed a transfer test where longer paths make area rank ambiguous. It lost one training solve and one validation solve relative to iteration 104.

Iteration 106 compared turn counts within each partition just before ranking regions by area. It recovered both lost solves, matched iteration 104 on all six metrics and passed the transfer test with longer paths.

Iteration 107 used neighbor counts to describe the first occupied cell along each diagonal. Training gained five solves and lost two. Validation accuracy held steady. A new transfer test changed the dimensions of both the object and the grid, the directions of the markings and their color.

Iteration 108 counted the rarest color within each connected region and pooled the counts into bins matching the output dimensions. It passed a transfer test with larger regions and a new color. It gained one training solve and lost one validation solve.

Iteration 109 restricted the directional comparisons to cases where both axial neighbors agree with each other and differ from the diagonal neighbor. It recovered one training solve. Validation accuracy stayed at 60/100.

Iteration 110 required the number of connected foreground regions to equal the output area in every demonstration before pooling region counts. It regained one validation solve, preserved training accuracy and passed both new transfer tests.

Iteration 111 gave edge positions priority over absolute coordinates and added two weighted Manhattan distances. It gained one training solve and lost one. Validation accuracy, depth and reuse matched iteration 110. Two new tests checked transfer to larger grids and to unseen spacings between points.

Iteration 112 considered rotations and reflections before testing edge positions. It recovered the training loss and tied iteration 110 on all three validation metrics. It kept the same 24 primitives and passed the four new transfer tests from iterations 107, 108 and 111.

Iteration 113 inferred a rotation center from same-colored cell pairs. The resulting quarter-turn symmetry appeared in four exact training solutions. It gained two training solves and tied iteration 112 on validation accuracy.

Iteration 114 used votes from occupied rows and columns to estimate reflection axes. Allowing the search to copy from a partial reflection inside a conditional program lost one validation solve and failed a synthetic test for tied regions.

Iteration 115 restricted the new reflection candidates to complete predictions that match every demonstration. This recovered the validation solve and passed the transfer tests for both obstructed reflections and tied regions.

Iteration 116 allowed scans on grids that had been aligned by counting color changes. It gained one training solve, lost two and tied iteration 115 on validation accuracy.

Iteration 117 inferred a missing color and a repeating rectangle separately for each input. The search could shift the result by one cell along either axis. This tied iteration 115 on both accuracy measures. In one training case the demonstrations admitted two opposite shifts that disagreed on the query.

Iteration 118 tried positive source offsets first when shifting a repeating pattern. It also allowed agreement within each row or column separately, using the most occupied lines as references. It gained two training solves and tied iteration 115 on all three validation metrics. One training gain depended on reversing the order of otherwise tied shifts.

Iteration 119 dropped the shifted patterns and allowed a second partition to restrict grouping. Letting conditional programs use the resulting colors lost a validation solve and introduced two training regressions.

Iteration 120 required the group colors to explain all demonstrations before using them. It recovered the validation loss, retained both direct grouping gains and resolved the two training regressions. Tests check grouping with and without connectivity, patterns with independent colors per row, transfer to different band heights and orientations, and rejection of a partial fit.

Iteration 121 tested a second form of augmentation in place of grouping by two partitions. It duplicated the center row and column of each demonstration pair and retried the search. Relative to iteration 115, it gained two training solves, lost three and lost one validation solve. All three training losses came from overriding a fit on rotations and transpositions.

Iteration 122 only duplicated center lines when the search found no acceptable fit on rotations and transpositions. It recovered the validation loss and matched iteration 120 on all three validation metrics. Iteration 120 solved one more training puzzle and avoided the extra search.

Iteration 123 used frequency ranks to look up either colors or their counts at output positions. It also allowed comparisons between numeric expressions and output coordinates. It gained one training solve over iteration 120 and tied all three validation metrics. A synthetic test transferred from three and four input colors to five.

Iteration 124 added counts of rows or columns with a given number of foreground cells. The search can compare those counts against positions in reading order or with the column order reversed. It gained one training solve and tied iteration 123 on all validation metrics. A synthetic test increased the input dimensions and asked for a count larger than any demonstration count.

Iteration 125 allowed a matching region to appear at several integer scales in the same grid. Each larger match reserved the cells it explained before the search tried a smaller scale. It gained one training solve and tied iteration 124 on all three validation metrics. Tests checked that smaller matches could still occur elsewhere and that learning on 1× and 2× examples transferred to a 3× query.

Iteration 126 started from iteration 124 and added translations by an occupied span or by the gap between bounding boxes. It gained two training solves and tied validation accuracy. Allowing span translations as intermediate predicates broke two existing tests for color layers, so this version was rejected.

Iteration 127 allowed a shift by the size of a color layer only if it predicted all demonstration layers exactly. It passed both tests that failed in iteration 126 and matched that version on training accuracy and all three validation metrics. New tests checked a larger number of layers, larger displacements and gaps along different axes.

Iteration 128 combined the scaled matching from iteration 125 and the relative translations from iteration 127. It gained one training solve over iteration 127 and tied all three validation metrics. The 1,200 lines of readable source include the DSL and search.

Iteration 129 exchanged scaled matching for comparisons with the nearest selected position and parity of the row or column displacement. One training gain and one loss left all six aggregate metrics unchanged. Iteration 128 retains the tested transfer to larger magnifications.

Iteration 130 disabled alignment by the number of color changes during augmentation for outputs of unchanged size. This gained one training solve over iteration 128 and lost two validation solves. The retained version keeps alignment available.

Iteration 131 exchanged scaled matching for cumulative foreground counts along rows and columns. It could compare counts from opposite ends and transferred to a taller synthetic grid. It tied iteration 128 on training accuracy and lost two validation solves.

Iteration 132 allowed a scan to use both diagonals from earlier rows or columns and shifts of up to five cells. It passed a transfer test on a larger grid but lost two training solves and one validation solve relative to iteration 128.

Iteration 133 kept the shorter scan for the first background choice and tried the wider scan on alternate backgrounds when conditional search failed. It gained one training solve over iteration 128 and matched all three validation metrics.

Iteration 134 charged one operation for each reference to the aligned input grid. It tied iteration 133 on training accuracy and lost two validation solves.

Iteration 135 restored iteration 133’s scoring and allowed the wider scan to compete with expensive conditional programs. A synthetic test taught the solver on grids up to eight rows tall and checked its prediction on a 13-row grid. This version gained one validation solve and held training accuracy steady relative to iteration 133.

Iteration 136 started from iteration 133 and added diagonal symmetry to the measurements of each group. It gained one training solve and one validation solve relative to iteration 133. The test checks symmetry in local coordinates for groups at different offsets in a rectangular grid.

Iteration 137 combined the scan search from iteration 135 with diagonal symmetry from iteration 136. It gained one validation solve over either change alone. All 24 primitives appeared in at least four distinct exact training solutions.

Iteration 138 replaced counts of occupied bands in the dimension search with counts of groups tied for the largest area within a selected color. It also charged two operations for each slice. Training lost two solves and validation tied iteration 137.

Iteration 139 started from iteration 137 and tested both diagonal axes of each group. A synthetic test checked that mirroring an asymmetric group exchanges its two diagonal symmetry measurements. Training accuracy held steady and validation lost one solve.

Iteration 140 tried both scan widths for every background and allowed classification to replace expensive fits. It solved the same training puzzles with slightly shallower programs. Iteration 137 matched all three validation metrics with fewer scan candidates.

Iteration 141 counted the enclosed cells farthest from the foreground along each row and column. It gained one training solve over iteration 137 and tied all three validation metrics. It failed a transfer test with enclosed regions of unequal sizes.

Iteration 142 measured each cell’s Manhattan distance to the centroid of its own group, rounded down. It projected the enclosed cells tied for the smallest distance onto both axes. It solved the same training puzzles as iteration 141 and transferred to larger grids containing rectangles of different sizes.

Iteration 143 grouped cells by their nearest occurrence of a candidate background color. The search could choose the least frequent other color within each group. It gained one training solve and lost one validation solve relative to iteration 137.

Iteration 144 combined the group measurements from iteration 142 with the nearest-point search from iteration 143. It retained both training gains and matched iteration 143 on validation.

Iteration 145 moved the nearest-point feature to the second pass, where it competes only when the first conditional program is missing or costs more than eight operations. It retained both training gains and matched iteration 137 on all three validation metrics. A synthetic test increased the number of points from three to four, changed their positions and introduced a new color.

Iteration 146 counted foreground cells in diagonal and periodic groups and allowed the search to combine these counts with shifts and visibility tests. It passed a synthetic test on a larger rectangle but lost one training solve and two validation solves relative to iteration 145.

Iteration 147 reused the matrix of candidate tests across decision tree branches. It reproduced iteration 145’s full training scorecard and all three validation metrics.

Iteration 148 gave changed and unchanged cells equal weight in all searches over restricted sets of features. It also considered neighbor counts alongside shifts and visibility and skipped duplicate comparisons. It gained one training solve and lost two. Validation accuracy stayed at 63/100.

Iteration 149 kept the original searches and added a separate weighted search over shifts, visibility and neighbor counts. It recovered both training losses from iteration 148 and kept the new solve. Validation accuracy stayed at 63/100. A synthetic test increased the grid size and the gaps between the visible cells.

Iteration 150 carried the color consistency penalty through later comparisons, including the search over transformed demonstrations. It gained one training solve and matched all three validation metrics from iteration 149.

Iteration 151 grouped cells by which side of their group’s centroid they occupied on each axis. Both painting and crop selection could use these positions. It gained one training solve and lost one. It passed transfer tests on longer objects in both orientations, but lost two validation solves.

Iteration 152 restricted these tests to foreground pixels within connected components and excluded them from crop selection. It recovered the training loss from iteration 151 and one of the two validation losses.

Iteration 153 measured positions within connected regions of a single color only in the second pass. It matched all three validation metrics from iteration 150. Only one training solution changed. Iteration 150 keeps the smaller search space.

Iteration 154 exchanged matching by relative position for selection of the largest solid rectangles in a mask. The new operation appeared in seven exact training solutions. The exchange gained two training solves, lost four and left validation accuracy unchanged.

Iteration 155 added visibility tests for foreground cells outside the second most frequent color. It gained one training solve over iteration 150 and matched all three validation metrics. A synthetic transfer test failed when two markers aligned along the same row or column.

Iteration 156 replaced the leave-one-out search with a retry for grids that lacked an exact demonstration fit. It aligned the most occupied edges before learning a scan and reversed each alignment on the predictions. It transferred to a larger synthetic grid in all eight orientations. It gained two training solves and lost two relative to iteration 150. Validation lost one solve.

Iteration 157 excluded the source cells from the visibility masks in iteration 155. It matched that iteration on all six metrics and passed the test with aligned markers, including a larger query and a different color palette.

Iteration 158 combined edge alignment with leave-one-out search. It allowed scans to compete with existing fits and retried alignment even when every grid used the same orientation. It gained two training solves, lost four and lost one validation solve relative to iteration 150.

Iteration 159 tried classification before alignment, skipped uniform orientations and restricted the new scans to cases without an exact fit. It recovered all four training losses and the validation loss from iteration 158. The scan transferred to a larger synthetic grid under all eight rotations and reflections. Two existing tests failed because direct alignment by color changes required a previous fit.

Iteration 160 let both scan widths use colors shared by cells in a periodic group. It transferred to wider synthetic grids with periods of two, three and four. It lost two validation solves and failed a test that required a wider scan to replace an expensive conditional fit.

Iteration 161 limited the periodic features to the narrower scan. It recovered the wider scan transfer test, one training solve and one validation solve relative to iteration 160.

Iteration 162 restored alignment by color changes for grids without an exact fit. It tries edge-aligned scans only if the first alignment also fails, and keeps the original set of scan features. It passed both alignment tests that failed in iteration 159, retained both new training solves and matched all three validation metrics from that iteration.

Iteration 163 exchanged edge-aligned scans for a search over joins of regions separated by solid rows or columns. The joins transferred to larger synthetic grids with wider separators. Training gained two solves and lost two, and validation accuracy stayed at 63/100. Iteration 162 retains the scan across all eight orientations.

Iteration 164 ordered crop masks by cost before discarding masks that agreed on the demonstrations. It gained one training solve and lost another when a fixed color displaced an object measurement. Validation accuracy was unchanged.

Iteration 165 added color transfer among components with identical shapes at different positions. It gained one training solve and matched the validation metrics from iteration 164. A synthetic test transferred successfully when the original colors stayed in place, but failed when the output needed to erase the originals.

Iteration 166 sorted only the measurements used for selecting regions. Fixed colors still followed those selections. This recovered the training loss from iteration 164 and kept its gain. A regression test checks that two masks that agree on both demonstrations lead to a consistent choice on a new input regardless of their enumeration order.

Iteration 167 combined that ordering with shape matching. It tested agreement across matching shapes before contact and row features. Both versions of the synthetic transfer test passed with previously unseen shapes, including the version that erases the original colors. Training gained one solve over iteration 166. Validation accuracy was unchanged.

Iteration 168 reopened a search state if a cheaper program matched its demonstration grids and query dimensions. It lost one solve on each split, so the solver kept the original policy of retaining the first program for each state.

Iteration 169 added the least frequent input color to the background choices after aligning examples. A synthetic test transferred to a different orientation, palette and grid size. Training gained one solve and lost one relative to iteration 167. The loss occurred when a fixed color and a frequency rank agreed on the demonstrations and disagreed on the query.

Iteration 170 offered the least frequent color during alignment only when that color differed across demonstrations. It recovered the training loss from iteration 169. It failed an existing test for counting turns on longer paths, so it was rejected.

Iteration 171 required at least three colors per input for the extra background choice during alignment. It matched all six metrics from iteration 170 and passed the longer-path and alignment tests.

Iteration 172 compared each cell’s row and column with its group’s centroid. The search learned to select half of each object on either axis and transferred to larger objects with both even and odd lengths. The extra comparisons displaced an alignment program on training and cost one validation solve.

Iteration 173 limited the new position measurements to connected groups. It recovered the training loss and passed the transfer tests on larger objects. Validation stayed at 62/100.

Iteration 174 started from iteration 171 and allowed each cell to move relative to its own reference point. The synthesized program transferred to a larger grid with more reference points, new colors and longer displacements. It added one training solve and matched all three validation metrics from iteration 171.

Iteration 175 allowed a crop after matching and painting. Giving priority to regions with more observations kept a single marker from displacing a more constrained match. A synthetic test transferred from scales of 1× through 3× to 5× under a palette change. Training gained two solves and validation matched all three metrics from iteration 174.

The [palette check](arc_heuristic/verify.py) permutes all ten labels independently for each of the 300 development puzzles and checks that the selected program is invariant and the predictions transform accordingly.

**[Heuristic learning for ARC-AGI-3](arc3/README.md).** A separate 71 KB agent clears all 183 levels across 25 games and scores **100%** in the offline SDK. The rules were developed on these games. The semi-private and private sets remain untested.

## ARC-AGI-3 · SK48, level 1

![The agent slides a rod through the red bead, retracts it to pass blue, then picks up green and blue in 14 moves.](arc3/sk48.gif)

[Watch the 14-move replay](arc3/sk48.mp4) · [Read the bead solver](arc3/beads.py) · [See the scorecard](arc3/results.csv)
