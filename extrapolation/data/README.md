<!--
Data acquisition: Inflation biaxial testing protocols. cite Feruzzi paper.

There are the following types of input data files - they contain the same data but in different formats. List all types of data files, explain what all they contain and in what structure.

How to go between data formats - Data processing scripts - single .mat to single xlsx files - input_processing_data.py. split mat (fl and pd) to single xlsx - input ...abhay.py
Which formats are compatible with the neural network?

If you can get your data in one of these formats, you can run the neural network.

Samples that we have - 3 types of veins obtained from these animals (cite papers if needed). Explain file structure.
-->

## Input Data Documentation

### Overview
This folder contains passive inflation biaxial testing data used as inputs for the VeinCANN neural network. The experimental setup follows standard pressure-diameter and force-length testing protocols, as described by Ferruzzi, Bersi, and Humphrey (2013).

The data are stored in a few equivalent formats so they can be inspected, processed, or used directly for model fitting.

### Data formats
The same sample data may appear in multiple formats:

- `.mat`: original MATLAB data files with unloading curves and sample geometry.
- `.xlsx`: processed Excel files with separate `FL` and `PD` sheets.
- `.csv`: processed curve-level files, with one file per loading protocol.

### Format structure
Each format stores the same test data, but at a different level of organization.

Combined `.mat` files keep `FL` and `PD` data together, e.g. saphenous and IVC samples:

```text
MechTest_split_processed_vein1.mat
└── passive
    └── unloading
        ├── H, L, OD, PHI
        ├── biaxial_Fl
        │   ├── test1 -> p10
        │   ├── test2 -> p60
        │   ├── test3 -> p100
        │   └── test4 -> p140
        └── biaxial_Pd
            ├── test1 -> invivo-5%
            ├── test2 -> invivo
            └── test3 -> invivo+5%
```

Separate `.mat` files split `FL` and `PD` into two files, e.g. jugular samples:

```text
JV_VG_Stanford_143_Fl.mat
└── passive
    └── unloading
        ├── H, L, OD, PHI
        └── biaxial_Fl
            ├── test1 -> p10
            ├── test2 -> p60
            ├── test3 -> p100
            └── test4 -> p140

JV_VG_Stanford_143_Pd.mat
└── passive
    └── unloading
        ├── H, L, OD, PHI
        └── biaxial_Pd
            ├── test1 -> invivo-5%
            ├── test2 -> invivo
            └── test3 -> invivo+5%
```

Converted `.xlsx` files store one sample per workbook:

```text
unloading_data_sample.xlsx
├── FL sheet
└── PD sheet
```

Curve-level `.csv` files store one protocol per file:

```text
sample_folder/
├── sample_fl10.csv
├── sample_fl60.csv
├── sample_fl100.csv
├── sample_fl140.csv
├── sample_pd95.csv
├── sample_pd100.csv
└── sample_pd105.csv
```

Common fields:

- Geometry fields: unloaded thickness (`H`), length (`L`), outer diameter (`OD`), and opening angle (`PHI`) when available.
- `FL` labels: `p10`, `p60`, `p100`, `p140`.
- `PD` labels: `invivo-5%`, `invivo`, `invivo+5%`.

`.xlsx` columns:

- `Pressure_mmHg`
- `Outer_Diameter_microm`
- `Force_g`
- `Axial_Stretch`
- `Loaded_Length_mm`
- `H`, `L`, `OD`, `PHI`
- `test_case`

`.csv` columns:

- `lambda_theta`
- `sigma_theta_kPa`
- `lambda_z`
- `sigma_z_kPa`
- `pressure_kPa`
- `od_mm`
- `length_mm`
- `F_transducer_mN`
- `F_vessel_mN`

### Converting between formats
Use the scripts in `Data_processing_scripts/` to convert raw MATLAB files into formats used by the neural network.

- Combined `.mat` to `.xlsx`: use `combined_mat_to_excel.py`.
- Split `FL`/`PD` `.mat` files to `.xlsx`: use `split_mat_to_excel.py`.
- Combined `.mat` to curve-level `.csv`: use `mat_to_csv/combined_mat_to_curve_csv.m`.
- Update the input paths, output paths, and specimen names inside the script before running.

Processing scripts:

| Script | Purpose |
| --- | --- |
| `combined_mat_to_excel.py` | Convert one combined `.mat` file to one `.xlsx` file. |
| `split_mat_to_excel.py` | Convert separate `FL` and `PD` `.mat` files to one `.xlsx` file. |
| `combined_mat_to_curve_csv.m` | Batch convert combined `.mat` files to curve-level `.csv` files. |
| `compute_fl_stress_stretch.m` | Helper used by the CSV conversion script for one `FL` curve. |
| `compute_pd_stress_stretch.m` | Helper used by the CSV conversion script for one `PD` curve. |

### Neural network compatibility
The neural network can use processed `.xlsx` files or curve-level `.csv` folders.

- Use `.xlsx` files with `--input_mode excel`.
- Use curve-level `.csv` folders with `--input_mode clean_csv`, `csv`, or `veinsdf`.
- Raw `.mat` files must be converted before model fitting.
- If new data can be converted to one of these processed formats, it can be used with the network.

### Included samples
- `Jugular_vein`: jugular samples with split `FL`/`PD` `.mat` files, converted `.xlsx` files, and curve-level `.csv` folders.
- `Inferior_vena_cava`: IVC samples with combined `.mat` files and curve-level `.csv` folders.
- `Saphenous_vein`: saphenous samples with combined `.mat` files, converted `.xlsx` files, and curve-level `.csv` folders.
- Sample folders contain the individual `FL` and `PD` CSV curves for that specimen.

### Citations
- Ferruzzi, J., Bersi, M. R., & Humphrey, J. D. (2013). Biomechanical phenotyping of central arteries in health and disease: Advantages of and methods for murine models. Annals of Biomedical Engineering, 41(7), 1311-1330. https://doi.org/10.1007/s10439-013-0799-1
- Jugular vein data: Ramachandra, A. B., Wang, H., Wnorowski, A., Schwarz, E. L., Pickering, J., Heiler, J. C., Lucian, H. J., Hironaka, C. E., Tran, N. A., Liu, Y., Khan, M. O., Obafemi, O., Tada, Y., Kahn, A. M., Sayed, N., Wu, J. C., Humphrey, J. D., Boyd, J. H., & Marsden, A. L. (2022). Biodegradable external wrapping promotes favorable adaptation in an ovine vein graft model. Acta Biomaterialia, 151, 414-425. https://doi.org/10.1016/j.actbio.2022.08.029
- Inferior vena cava and saphenous vein data are first published with this repository. Add the repository paper citation here once it is available.
