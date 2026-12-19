# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 10:41:40 2026

@author: kanin
"""
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator

def load_data():
    df = pd.read_csv("./datasets/removed_fragmented_molecules.csv")
    return df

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
    X = df["canon_smiles"]
    y = df["logPapp"]
    desc_df, fp_arr = featurize_smiles(X.to_list())
    fp_cols = [f"morgan_{i}" for i in range(fp_arr.shape[1])]
    fp_df = pd.DataFrame(fp_arr, columns=fp_cols, index=desc_df.index)
    X_features = pd.concat([desc_df, fp_df], axis=1)
    print("Feature matrix shape:", X_features.shape)
    #print(X_features.head())
    df = pd.concat([df["canon_smiles"],X_features,y], axis=1)
    print(df.head())
    df.to_csv("./datasets/featurized_dataset.csv", index = False)
    
if __name__ == "__main__":
    main()
    
