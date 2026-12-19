# Program created on 19 December 2026
import pandas as pd
from rdkit import Chem
from rdkit.Chem.SaltRemover import SaltRemover

def load_data():
    df = pd.read_csv("./datasets/removed_duplicates.csv")
    return df

def is_fragmented(smi):
    mol = Chem.MolFromSmiles(smi)
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    n_frags = len(fragments)
    if n_frags == 1: return False
    return True

def get_fragmented_smiles(df):
    fragmented_smiles = df[df["has_fragments"]==True]["canon_smiles"]
    return fragmented_smiles

def drop_fragmented_data(df):
    return df[df["has_fragments"]==False]

def main():
    df = load_data()
    df["has_fragments"] = df["canon_smiles"].apply(is_fragmented)
    print(df.head())
    print(df["has_fragments"].value_counts()) # 1057 compounds don't have fragments, 14 compounds have fragments
    print(get_fragmented_smiles(df))
    cleaned_df = drop_fragmented_data(df)
    cleaned_df.to_csv("./datasets/removed_fragmented_molecules.csv",index=False)
if __name__ == "__main__":
    main()