# Jülich pedestrian experiments (HERMES 2009 corridor and bottleneck)

| | |
|---|---|
| **Role** | Validation only: a check of the microsimulation's walking model, meaning speed against density and flow through a bottleneck. Melbourne's counts can't test how a crowd moves (CLAUDE.md, "Evaluation"). Nothing is trained on this data. |
| **Provider** | Pedestrian Dynamics Data Archive, Institute for Advanced Simulation (IAS-7), Forschungszentrum Jülich (https://ped.fz-juelich.de/da/). Experiments run in the BMBF-funded HERMES project with the University of Wuppertal, Messe Düsseldorf, Hall 2, 12 May 2009. |
| **License** | **CC BY 4.0.** That's the archive's terms ("Except where otherwise noted, content on this wiki is licensed under ... CC Attribution 4.0 International"). Neither dataset page notes anything else, and the archive asks users to name the source. The DOI records at DataCite carry no licence field. Checked 4 December 2026. Credit the archive, the HERMES project and the two DOIs below. |
| **Datasets** | Unidirectional flow, open boundary condition, 2D: DOI 10.34735/ped.2009.14 (Zhang et al., *J. Stat. Mech.* P06004, 2011). Pedestrian flow through a bottleneck: DOI 10.34735/ped.2009.6 (Liao et al., *Transportation Research Procedia* 2, 2014). |
| **Access** | `python -m src.ingest.juelich` downloads the two metadata files and the two trajectory zips (about 24 MB). `--parse` then writes the tables below. Videos are never fetched. |
| **Files** | `data/raw/juelich/`: `2009unidirectional_open_metadata.json`, `2009unidirectional_open_trajectories_txt.zip`, `2009bottleneck_metadata.json`, `2009bottleneck_trajectories_txt.zip`, plus `MANIFEST.json` (URL, size, SHA-256, DOI and licence per file). |

## What the parse gives

| Table | One row per | Contents |
|---|---|---|
| `corridor_trajectories.parquet` | person and frame (1,728,620 rows) | `run`, `person`, `frame`, `x`, `y`, `z` in metres (the files are in centimetres) |
| `corridor_runs.parquet` | run in the metadata (32) | `run`, `participants`, `wkt` (the run's geometry in metres), `parameters` (entrance, corridor and exit widths), `status` |
| `bottleneck_trajectories.parquet` | person and frame (554,420 rows) | as above |
| `bottleneck_runs.parquet` | run (5) | as above; `parameters` holds the bottleneck width |

- **Corridor:** 29 runs with trajectories, 61 to 351 people each and 5,520 people in all. The corridor is 1.8, 2.4 or 3 m wide and 8 m long, and is entered through one or two openings 0.5 to 3 m wide and left through an exit 0.7 to 3 m wide. People walk towards −y.
- **Bottleneck:** 5 runs of 348 to 352 tracked people each. The metadata gives 400 participants per run. The bottleneck is 2.4, 3.0, 3.6, 4.4 and 5.0 m wide.
- **Frame rate:** 16 frames a second, from the archive's pages. Positions are head positions from overhead cameras (median height 1.72 m).

## Known issues

- **Three corridor runs have no trajectory file:** `uo-080-300-300-3`, `uo-140-240-240oM` and `uo-240-240-100oM`. The metadata marks them "data revised".
- **The metadata's geometry is open at the sides.** The corridor walls and the bottleneck's obstacles sit inside a larger rectangle, so a simulated person could walk round them. Nobody did in the experiments, and the check closes those sides (`src/simulation/microsim_validation.py`).
- **People are tracked only inside the cameras' view.** The waiting area before the entrance is out of view, so each person's first tracked position is where they enter the view, not where they started.
- **The bottleneck runs track about 350 of the 400 participants.**
