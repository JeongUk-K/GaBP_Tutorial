# COSMO-Bench

**Abstract:** Recent years have seen a focus on research into distributed optimization algorithms for multi-robot Collaborative Simultaneous Localization and Mapping (C-SLAM). Research in this domain, however, is made difficult by a lack of standard benchmark datasets. Such datasets have been used to great effect in the field of single-robot SLAM, and researchers focused on multi-robot problems would benefit greatly from dedicated benchmark datasets. To address this gap we design and release the Collaborative Open-Source Multi-robot Optimization Benchmark (COSMO-Bench) -- a suite of 24 datasets derived from a state-of-the-art C-SLAM front-end and real-world LiDAR data.

For detailed descriptions on the dataset creation methodology please see the related publication at: [1] https://arxiv.org/abs/2508.16731


This entry hosted through Carnegie Mellon University libraries serves to host the official benchmark release in perpetuity. However, we also support a user dedicated website that provides a somewhat easier user interface at [cosmobench.com](cosmobench.com).

## CU-Multi Datasets [Sept 2025]
NOTE - Shortly after making this data available we were notified of some issues with the groundtruth of the CU-Multi data on which the `kittredge` and `main_campus` datasets are based. This issue has since been resolved and new versions of the affected datasets have been uploaded. If you are one of the handful of people that downloaded these datasets before September 15th 2025, update to the corrected versions. For users to verify that they have the correct versions of all datasets we additionally provide a checksum for all datasets. See below for instructions on how to use this to validate your copy. 


## Directory Structure
* `cosmobench/` - Contains the novel datasets developed for the cosmobench benchmark.   ([1] Section V)
    * `proradio` - Contains datasets generated using the Pro-Radio communication model. ([1] Section IV.C)
    * `wifi` - Contains datasets generated using the Wi-Fi communication model.         ([1] Section IV.C)
* `nebula/` - Contains the Nebula multi-robot datasets released alongside cosmobench.   ([1] Section V.A)
* `PARAMETERS.md` - Lists all of the parameters for pipeline components which were used to generate these datasets. ([1] Section IV.B)
* `cosmobench.chk` - Checksums (MD5) for all datasets contained in the `cosmobench/` directory.
* `nebula.chk` - Checksums (MD5) for all datasets contained in the `nebula/` directory.

All cosmobench datasets are named `<sequence name>_<communication model>.jrl`, the nebula dataets are named `<sequence_name>.jrl`.

For details on each dataset please see [1] Fig. 1 which provides summary information for all of the datasets contained in this benchmark.


## Dataset Format
All datasets are released in JRL format. Based on JSON, JRL datasets are human readable and can be parsed using any language with a JSON parser. For an in-depth description of the format please see [JRL](https://github.com/DanMcGann/jrl). This repository also includes a utility library for easy handling of JRL datasets in C++ or python.


## Author Information

Authors: Daniel McGann, Easton Potokar, Michael Kaess

* Corresponding Author Contact Information
    * Name: Daniel McGann
    * Institution: Carnegie Mellon University
    * Email: danmcgann@cmu.edu


## Data Validation (Linux Systems)
To validate that you have the correct versions of all datasets download the checksum `.chk` files and place them in a directory containing `cosmobench/` and `nebula/` directories and run the following commands.
```
md5sum -c cosmobench.chk
md5sum -c nebula.chk
```
This will list all of the contained files and should report `OK` for all datasets. If you see any issues, please re-download the data.