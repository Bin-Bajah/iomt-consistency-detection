import sys, numpy as np, pandas as pd
df = pd.read_csv(sys.argv[1])
pd.set_option("display.width", 200)
print(df.shape); print(df.dtypes.to_string())
print(df.head(3).T.to_string())
print("missing:", int(df.isna().sum().sum()))
num = df.select_dtypes("number")
print("inf:", int(np.isinf(num).sum().sum()))
print("negative cols:", {c:int((num[c]<0).sum()) for c in num if (num[c]<0).any()})
print(df.nunique().to_string())
for c in ["Label","Attack Category","Dir","Flgs","Sport","Dport"]:
    if c in df: print(df[c].astype(str).value_counts().head(12).to_string())
print(pd.crosstab(df["Attack Category"], df["Label"]))
print("exact dup rows:", int(df.duplicated().sum()))
for c in df.select_dtypes(exclude="number"): 
    print(c, "sample:", df[c].unique()[:6])
print(num.describe().T.to_string())
