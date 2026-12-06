#!/bin/bash
python -m openqcd_gp_tuner parse-log "$1" --mpi-err "$2" --space examples/search_space.json  --db work/observations.jsonl --replace-existing
python -m openqcd_gp_tuner suggest   --space examples/search_space.json   --db work/observations.jsonl   --out work/next_candidate.json   --seed 7
python -m openqcd_gp_tuner render   work/next_candidate.json   --space examples/search_space.json   --template examples/input_template.in   --out work/next_input.in
python -m openqcd_gp_tuner dashboard   --space examples/search_space.json   --db work/observations.jsonl   --candidate work/next_candidate.json   --out work/dashboard.html
