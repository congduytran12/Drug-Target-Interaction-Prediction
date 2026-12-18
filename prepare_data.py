"""Download BindingDB_Kd from TDC and write BindingDB.csv (the file every training and evaluation script reads).

    python prepare_data.py

Raw Kd in nM, harmonized with max_affinity as in the first version of this project; no scaling is applied here.
The repository already contains a snapshot of the result, so you only need this to rebuild it.
"""
import pandas as pd
from tdc.multi_pred import DTI

data = DTI(name="BindingDB_Kd")
data.harmonize_affinities(mode="max_affinity")
split = data.get_split()
df = pd.concat([pd.DataFrame.from_dict(split[k]) for k in ("train", "valid", "test")])
df.to_csv("BindingDB.csv")
print(f"wrote BindingDB.csv: {len(df)} rows")
