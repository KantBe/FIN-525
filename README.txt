Files have been provided by the Professor for the project. They are bbo for european stocks from 2008 to 2016.

The arborescence of the repository should be as follows:
FIN-525/
├── analysis.py
├── make_results_demo.py
├── make_results_mt.py
├── pair_dislocation.py
├── pair_dislocation_advanced.py
├── run_all_codes.py
├── simple_strat.py
└── EUR/
    └── bbo/
        ├── 1COV.DE/
        │   ├── 2016-05-23-1COV.DE-bbo.parquet
        │   ├── 2016-05-24-1COV.DE-bbo.parquet
        │   └── ...
        ├── AAL.L/
        │   ├── 2010-01-04-AAL.L-bbo.parquet
        │   ├── 2010-01-05-AAL.L-bbo.parquet
        │   └── ...
        └── ...

The code can be run in (i) full with `python3 run_all_codes.py` or in (ii) demo mode with `python3 run_all_codes.py --demo`.
The demo code will only process demo files from the 1st to 3rd June 2016.
