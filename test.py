from config import EXPECTED

print(EXPECTED.get("220"))

import pandas as pd

df = pd.read_csv("data/fedlex_html/_download_log.csv", dtype={"SR_Nummer": str})
print(df[df["SR_Nummer"] == "220"].url.values[0])