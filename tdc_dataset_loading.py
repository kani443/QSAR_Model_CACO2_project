import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
import matplotlib.pyplot as plt

def load_data():
    data = pd.read_csv("./datasets/dataset-source-doi-10_1021-acs_jcim_5b00642.csv")
    return data

def handle_duplicates(df):
    smiles = df.columns[2]
    target = df["logPapp"]
    #print(min(df["logPapp"]))
    #print(max(df["logPapp"]))
    df["canon_smiles"] = df[smiles].apply(to_canonical)  # get same smiles for duplicated values
    # df = df.dropna(subset=["canon_smiles",target]).copy()
    # grouped = (df.groupby("canon_smiles")["logPapp"].agg(count="count", mean="mean", min="min", max="max",std="std").reset_index())
    # print(grouped)
    # print(df["canon_smiles"])
    duplicates_sds = []
    grouped = df.groupby("canon_smiles")["logPapp"].agg(count="count", min="min", max="max", mean="mean",
                                                        sd="std").reset_index()
    for i in range(len(grouped)):
        if grouped.iloc[i]["count"] > 1:
            duplicates_sds.append(grouped.iloc[i]["sd"])
    #print(duplicates_sds)
    duplicates_sds = np.array(duplicates_sds)
    #print("Maximum standard devn in duplicated molecule's log Papp values", duplicates_sds.max())
    #print("Minimum standard devn in duplicated molecule's log Papp values", duplicates_sds.min())
    #print("Mean of standard devn of duplicated molecule's log Papp values", duplicates_sds.mean())
    #print("Std devn standard devn in duplicated molecule's log Papp values", duplicates_sds.std())
    # fig, ax = plt.subplots()
    # ax.boxplot(duplicates_sds)
    # plt.show()
    q1, q3 = np.percentile(duplicates_sds, [25,75])
    iqr = q3 - q1
    upper_whisker = q3 + 1.5*iqr
    excl = []
    for i in range(len(grouped)):
        if grouped.iloc[i]["sd"] > upper_whisker:
            excl.append(grouped.iloc[i]["canon_smiles"])
    for i in excl:
        df = df[df["canon_smiles"]!=i]
    df = df.drop_duplicates(subset=["canon_smiles"])
    return df

def eda(df):
    print(df.columns)
    print("Rows:", len(df))
    print("Missing values:\n", df.isna().sum())
    print("Duplicate SMILES:", df.iloc[:, 2].duplicated().sum())
    print(df["name"]) # not consistent, some chemical names, some common names

def to_canonical(smi):
    mol = Chem.MolFromSmiles(str(smi).strip())
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None


def featurize_smiles(smiles_list:list[str]):
    DESCR_FUNCS = {
        "MolLogP": Descriptors.MolLogP,
        "TPSA": Descriptors.TPSA,
        "MolWt": Descriptors.MolWt,
        "HeavyAtomCount": Descriptors.HeavyAtomCount,
        "NumRotatableBonds": Descriptors.NumRotatableBonds,
        "NumHDonors": Descriptors.NumHDonors,
        "NumHAcceptors": Descriptors.NumHAcceptors,
        "NumAromatic": Descriptors.NumAromaticRings,
    } # only baseline features
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    dpsc_rows = []
    fp_rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        dpsc_rows.append({name: fn(mol) for name, fn in DESCR_FUNCS.items()})
        fp_rows.append(morgan_gen.GetFingerprintAsNumPy(mol).astype(np.float32))
    dpsc_df = pd.DataFrame(dpsc_rows)
    fp_arr = np.vstack(fp_rows)
    return dpsc_df, fp_arr

def main():
    df = load_data()
    smiles = df.columns[2]
    target = df["logPapp"]
    #print(min(df["logPapp"]))
    #print(max(df["logPapp"]))
    df["canon_smiles"] = df[smiles].apply(to_canonical) # get same smiles for duplicated values
    df = handle_duplicates(df)
    X = df["canon_smiles"]
    y = df["logPapp"]
    desc_df, fp_arr = featurize_smiles(X.to_list())
    fp_cols = [f"morgan_{i}" for i in range(fp_arr.shape[1])]
    fp_df = pd.DataFrame(fp_arr, columns=fp_cols, index=desc_df.index)
    X_features = pd.concat([desc_df, fp_df], axis=1)
    print("Feature matrix shape:", X_features.shape)
    print(X_features.head())
if __name__ == "__main__":
    main()