# BehavIoT Dataset

This directory is the expected mount point for the **BehavIoT (IMC '23) dataset**, which is the source of the raw network traces processed by Metis. The dataset is **not redistributed in this repository** and must be obtained directly from the original authors under the terms of their data sharing agreement.

## Citation

Use of the BehavIoT dataset requires citing the following paper:

> **BehavIoT: Measuring Smart Home IoT Behavior Using Network-Inferred Behavior Models**
> Tianrui Hu, Daniel J. Dubois, David Choffnes
> *Proceedings of the Internet Measurement Conference (IMC) 2023*

```bibtex
@inproceedings{hu-imc23,
    title     = {{BehavIoT: Measuring Smart Home IoT Behavior Using Network-Inferred Behavior Models}},
    author    = {Hu, Tianrui and Dubois, Daniel J. and Choffnes, David},
    booktitle = {Proc. of the Internet Measurement Conference (IMC)},
    year      = {2023}
}
```

## Accessing the Dataset

The dataset is distributed by the Mon(IoT)r Research Group at Northeastern University and requires a one-time email request to obtain access. To request access, read the data sharing agreement on the dataset's distribution page:
   <https://moniotrlab.khoury.northeastern.edu/behaviot-dataset-imc23/>


## Use in This Codebase

The Metis preprocessing stage (`scripts/s1_preprocessing/metis_preprocess.py`) reads PCAP paths from the manifest files in `inputs/` (`idle.txt`, `train.txt`, `test.txt`, `dns.txt`) and processes them into the per-device standardized CSVs that subsequent stages consume. Each PCAP path listed in those manifests must follow the layout `{prefix}/{device}/{activity}/{filename}.pcap`, where `{device}` matches a device name in `scripts/config.py:DEVICE_TYPES` and `{activity}` is `idle` for idle traces or the event label for activity traces.

This directory is intentionally empty in the public release. Contributors who have obtained the dataset should populate it locally and ensure that the populated traces are excluded from version control.
