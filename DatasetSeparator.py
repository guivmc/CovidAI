import os
from matplotlib import pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

# Generate data paths with labels
def define_paths(data_dir):
    filepaths = []
    labels = []

    folds = [f for f in os.listdir(data_dir) 
             if os.path.isdir(os.path.join(data_dir, f)) and not f.startswith("__")]
    for fold in folds:
        foldpath = os.path.join(data_dir, fold)
        filelist = os.listdir(foldpath)
        for file in filelist:
            fpath = os.path.join(foldpath, file)
            filepaths.append(fpath)
            labels.append(fold)

    return filepaths, labels

# Concatenate data paths with labels into one dataframe ( to later be fitted into the model )
def define_df(files, classes):
    Fseries = pd.Series(files, name= 'filepaths')
    Lseries = pd.Series(classes, name='labels')
    return pd.concat([Fseries, Lseries], axis= 1)

# Split dataframe to train, valid, and test
def split_data(data_dir):
    # train dataframe
    files, classes = define_paths(data_dir)
    df = define_df(files, classes)
    strat = df['labels']
    train_df, dummy_df = train_test_split(df,  train_size= 0.8, shuffle= True, random_state= 123, stratify= strat)

    # valid and test dataframe
    strat = dummy_df['labels']
    valid_df, test_df = train_test_split(dummy_df,  train_size= 0.5, shuffle= True, random_state= 123, stratify= strat)

    return train_df, valid_df, test_df

def plot_label_counts(df, title):
    counts = df['labels'].value_counts()

    plt.figure()
    plt.bar(counts.index, counts.values)
    plt.title(title)
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    train_df, valid_df, test_df = split_data(current_dir)

    plot_label_counts(train_df, "Train DF Label Distribution")
    train_df.to_csv('train_covid.csv', sep=',', encoding='utf-8', index=False, header=True)
    plot_label_counts(valid_df, "Validation DF Label Distribution")
    valid_df.to_csv('validation_covid.csv', sep=',', encoding='utf-8', index=False, header=True)
    plot_label_counts(test_df,  "Test DF Label Distribution")
    test_df.to_csv('test_covid.csv', sep=',', encoding='utf-8', index=False, header=True)


if __name__ == "__main__":
    main()