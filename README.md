# Climate extremes amplify risks in insurance systems

This repository contains the code to reproduce the results presented in the manuscript.

## Data

Data sources are described in the Methods. The processed datasets required for replication are available from the corresponding authors upon reasonable request, subject to applicable terms of use. Place the datasets in `data/` at the repository root.

## Software requirements

The code was tested on Windows using Python 3.14.2. Run all commands from the repository root in an activated virtual environment.

Install the required packages with:

```sh
python -m pip install -r requirements.txt
```

## Replication

To reproduce the main and supplementary results, run:

```sh
python -I -B -X utf8 -u code/run.py
```

The main figures can also be reproduced using the following commands:

| Figure | Command |
| --- | --- |
| Figure 1 | `python -I -B -X utf8 -u code/run.py prepare overview` |
| Figure 2 | `python -I -B -X utf8 -u code/run.py prepare continuous` |
| Figure 3 | `python -I -B -X utf8 -u code/run.py prepare state state_figures` |
| Figure 4 | `python -I -B -X utf8 -u code/run.py prepare line_effects plots` |

Results are saved in `output/`. Figure layouts may differ from those in the manuscript.