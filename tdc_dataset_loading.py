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



def main():
    df = load_data()
    eda(df)
    smiles = df.columns[2]
    target = df["logPapp"]
    #print(min(df["logPapp"]))
    #print(max(df["logPapp"]))
    df["canon_smiles"] = df[smiles].apply(to_canonical) # get same smiles for duplicated values
    df = handle_duplicates(df)
    df.to_csv("./datasets/removed_duplicates.csv", index = False)

if __name__=="__main__":
    main()