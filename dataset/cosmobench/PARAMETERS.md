# Parameters

The COSMO-Bench datasets consist primarily of the measurements output from our baseline distributed Collaborative Simultaneous Localization and Mapping (C-SLAM) front-end. This front-end is documented in the COSMO-Bench publication. Here, we provide a detailed list of all the hyper-parameters used for the font-end component algorithms.


## Odometry: LOAM
We use an open-source implementation of LOAM provided through [evalio](https://github.com/contagon/evalio), with parameters:

```
# Local Map
num_local_map_scans: 3

# Feature Extraction
neighbor_points: 3
number_sectors: 6
max_edge_feats_per_sector: 5
max_planar_feats_per_sector: 50
edge_feat_threshold: 100.0
planar_feat_threshold: 1.0
occlusion_thresh: 0.5
parallel_thresh: 1.0


# Registration
max_icf_iterations: 20
position_convergence_thresh: 0.001
rotation_convergence_thresh: 0.0001
num_edge_neighbors: 5
max_edge_neighbor_dist: 2.0
min_line_fit_points: 3
min_line_condition_number: 5.0
num_plane_neighbors: 5
max_plane_neighbor_dist: 4.0
max_avg_point_plane_dist: 0.2
min_plane_fit_points: 4
```

For an explanation of these parameters see the following: [Local Map](https://github.com/contagon/evalio/blob/c159afcaf1e5047bb65edefe86908485804ad14f/cpp/bindings/pipelines/loam.h#L196), [Feature Extraction](https://github.com/DanMcGann/loam/blob/48fc3a8c05ec3ea19c57f9565f453292c36b9bdf/loam/include/loam/features.h#L37), [Registration](https://github.com/DanMcGann/loam/blob/48fc3a8c05ec3ea19c57f9565f453292c36b9bdf/loam/include/loam/registration.h#L40).


## Intra-Robot + Inter-Robot Loop-Closure Detection: ScanContext
We use an open-source implementation of the ScanContext descriptor and database found [here](https://github.com/DanMcGann/scan_context), with parameters:

```
# Descriptor
max_range: FROM_LIDAR
number_rings: 20
number_sectors: 60

# Database
kdtree_rebuild_threshold: 100
number_ring_key_nn: 5
query_distance_threshold: 0.4
```
For an explanation of these parameters see the following: [Descriptor](https://github.com/DanMcGann/scan_context/blob/d0e456d18848ee55ee227fafc6238c21cfb6bddc/scan_context/include/scan_context/scan_context.h#L25), [Database](https://github.com/DanMcGann/scan_context/blob/d0e456d18848ee55ee227fafc6238c21cfb6bddc/scan_context/include/scan_context/database.h#L30).


## Loop Closure Measurements: KISS-Matcher
We use the open-source implementation of KISS-Matcher provided by the original authors which can be found [here](https://github.com/MIT-SPARK/KISS-Matcher), with parameters: 

```
# KISS-Matcher
num_max_corr: 2000
rot_inlier_thresh: 10
thr_linearity: 1.0
trans_inlier_thresh: 10
use_quatro: false
use_voxel_sampling: true
voxel_size: 0.3
```
For an explanation of these parameters see the following: [KISS-Matcher](https://github.com/MIT-SPARK/KISS-Matcher/blob/3f8b3e56ff9148f6518f061f4c4c9cb251eff7f2/cpp/kiss_matcher/core/kiss_matcher/KISSMatcher.hpp#L32). Note: All unlisted params use default values listed in the code.