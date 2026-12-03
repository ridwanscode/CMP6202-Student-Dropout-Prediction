## Run locally or in Colab
- Extract this ZIP. Keep the notebook and grouped_student_data.csv in the same directory. In Colab, upload both to the working directory.
- Install requirements (locally: `python -m pip install -r requirements.txt`).
- Run `python analysis.py` or open the notebook and Run All. It creates `results/` with CSV tables and six PNG figures. `run_log.txt` records the completed local Python run.
- To verify against the official dataset, set `VERIFY_SOURCE=True` in the notebook or script and rerun with internet access. It retrieves the official CSV, checks every grouped count and saves the full raw CSV. The notebook switch was not executed during the local run. On 3 December 2026, a separate comparison retrieved all 4,424 original UCI records through web extraction and matched all 141 grouped counts exactly. See VERIFICATION.txt and uci_source_group_counts.csv.

## Source and reconstruction
Original: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
Direct CSV: https://archive.ics.uci.edu/static/public/697/data.csv
DOI: https://doi.org/10.24432/C5MC89
Licence: https://creativecommons.org/licenses/by/4.0/
Public mirror used for extraction: https://github.com/qtupi/Klasifikasi-Dropout-dan-Keberhasilan-Akademik-Mahasiswa-dengan-Machine-Learning/blob/main/mahasiswa.csv

The mirror has 4,424 rows and 36 predictors. Its first three records match the official CSV and the class totals are 1,421 Dropout, 794 Enrolled, 2,209 Graduate. Five predictors and the target were grouped into 141 nonempty combinations, then expanded in sorted order into 4,424 model rows. This is a derived, reduced dataset, not the original CSV or its original ordering. The independent source-group comparison was completed separately on 3 December 2026 (141/141 counts matched).
