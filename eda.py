# -*- coding: utf-8 -*-
"""
Created on Sat Dec 19 14:20:19 2026

@author: kanin
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def load_data():
    df = pd.read_csv("./datasets/featurized_dataset.csv")
    return df

def plot_hist(col):
    n_bins  = 25
    fig, ax = plt.subplots()
    ax.hist(col, bins=n_bins)
    plt.show()

def plot_box(col):
    fig, ax = plt.subplots()
    ax.boxplot(col)
    plt.show()
    col = np.array(col)
    q1, q2, q3 = np.quantile(col, [0.25,0.5,0.75])
    print(f"Q1: {q1}, Q2: {q2}, Q3: {q3}")
    iqr = q3 - q1
    upper_whisker = q3 + 1.5 * iqr
    lower_whisker = q1 - 1.5 * iqr
    print(f"Box plot upper whisker {upper_whisker}")
    print(f"Box plot lower whisker {lower_whisker}")
def main():
    df = load_data()
    print(df.columns)
    print("No of molecules", len(df))
    log_papp = df["logPapp"]
    # 1. view the distribution of CACO2 permeability
        # A) Histogram with a line chart
    plot_hist(log_papp)
        # B) A box plot
    plot_box(log_papp)
    # 2. Distribution of each parameter extracted using RDKit Descriptors
    # 3. Distribution of permeability for larger molecules num atom > 100
    # 4, Rm and correlation between mol wt. and log Papp
    # 5. Distribution of +ve and -ve Log Papp value (log Papp - all -ve)
    # 6. Bar plot for number of atoms
    # 5. Corrln b/w log Papp and rings, other descriptors
    # 6. Get Murcko Scaffolds
    # 7. Box plot of functional groups
    # 8. Corell b/n log Papp and functional groups
    # 9. Chemical space analysis of train and test data (also maybe include the external data from the website

    pass

if __name__ == "__main__":
    main()