# spike (throwaway)

Feasibility spike for "self-supervised rule induction" on 열반도 DWG drawings (2026-12-17).
Not product code. Pipeline: `dwgread -O JSON` (LibreDWG 0.13.3) -> `ext.py` (geometry, text, dimensions)
-> `an1.py` (part labels tied to geometry clusters, assembly dimensions) -> `an2.py` (rule induction,
leave-one-drawing-out scoring) -> `an3.py` (CSV reports). Paths are hard-coded to /tmp.
