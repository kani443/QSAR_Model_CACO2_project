import pandas as pd
import numpy as np
from rdkit import Chem

def load_data():
    data = pd.read_csv("./datasets/dataset-source-doi-10_1021-acs_jcim_5b00642.csv")
    return data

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
    smiles = df.columns[2]
    target = df["logPapp"]
    df["canon_smiles"] = df[smiles].apply(to_canonical)




if __name__ == "__main__":
    main()