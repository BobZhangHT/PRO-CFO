# PRO-CFO

## Overview

PRO-CFO uses both clinician-assessed toxicity (CTCAE) and patient-reported tolerability (PRO-CTCAE) to guide dose selection in phase I trials. The delayed-outcome design, f-PRO-CFO, uses fractional event counts when patient follow-up is incomplete.

```text
.
|-- src/pro_cfo/                 Dose rules, trial simulators and performance measures
|-- experiments/
|   |-- run_studies.py           Simulation studies and trial redesign
|   `-- build_paper_assets.py    Tables, numeric macros and figures
|-- tests/test_pro_cfo.py        Numerical and trial checks
|-- pyproject.toml
|-- requirements.txt
|-- README.md
|-- LICENSE
`-- .gitignore
```

## Quick Start

From the repository root, install the package and test dependencies with Python 3.10 or later.

```sh
python -m pip install -e ".[dev]"
```

Dose numbers start at 1. A next dose of 0 stops the trial. This example uses counts at three dose levels.

```python
from pro_cfo import pro_cfo_next_dose

decision = pro_cfo_next_dose(
    current=2, m=[3, 3, 0], x_c=[0, 1, 0], x_p=[1, 1, 0]
)
print("Next dose", decision.next_dose)
```

## Reproduce the studies and figures

Run the tests and check the full workflow with fewer replicates.

```sh
python -m pytest -p no:cacheprovider -v -W error
python experiments/run_studies.py --quick
python experiments/build_paper_assets.py
```

For the full simulations, sensitivity analyses, ablations, off-target validation, delayed outcomes and trial redesign, run both commands below.

```sh
python experiments/run_studies.py --all --workers 16
python experiments/build_paper_assets.py
```

Both modes write to the same paths. Each run replaces the previous study outputs. The asset builder reads the saved summaries in `results/tables/`, writes LaTeX tables and numeric macros there, and saves figures in `results/figures/`. You can rebuild the assets without rerunning the simulations.

## Tested environment

Python 3.12.10, NumPy 2.4.6, SciPy 1.16.3, pandas 2.3.3, Matplotlib 3.11.0 and Pillow 12.2.0.

The runner sets BLAS and OpenMP to one thread per worker. It spawns independent replicate streams and shares patient draws across designs within each replicate. The off-target study uses its own seed. For random curves, each paired comparison uses the mean of five trials per curve and accounts for fixed stratum sizes.

## Contact, citation and license

For questions about the code, contact Hengtao Zhang (`zhanght@gdou.edu.cn`) or open a GitHub issue.

Use this BibTeX entry to cite the software.

```bibtex
@misc{quZhangProCFO,
  author = {Qu, Yuanke and Zhang, Hengtao},
  title = {{PRO-CFO} software for phase I dose finding with clinician and patient reports},
  howpublished = {GitHub repository},
  url = {https://github.com/BobZhangHT/PRO-CFO}
}
```

Released under the [MIT License](LICENSE).
