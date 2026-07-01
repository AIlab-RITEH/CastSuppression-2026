from pathlib import Path
import pandas as pd
import re


# ---------- configurable "arguments" ----------
CSV_PATH = Path("")       # CSV with 'cast' and 'filestem'
LABEL_PARENT_FOLDER = Path("") # folder where the PNGs live
FILESTEM_COLUMN = "filestem"                                   # column with name without .png
EXTENSION = ".txt"                                             # image extension to append
CAST_COLUMN = "cast"
# ---------------------------------------------

def remove_fake_nocast(filename):
    pattern = r'\d+_fake_nocast_'
    return re.sub(pattern, '', filename)

def main():
    df = pd.read_csv(CSV_PATH, index_col=0)
    df["label_path"] = df[FILESTEM_COLUMN].apply(
        lambda stem: LABEL_PARENT_FOLDER / f"{stem}{EXTENSION}"
    )
    
    for i in range(len(df)):
        if df.iloc[i]["cast"] == 1:
            assert remove_fake_nocast(str(df.iloc[i]["label_path"]).split("/")[-1])[:-len(EXTENSION)] == str(df.iloc[i]["filestem"])
        else:
            try:
                assert str(df.iloc[i]["label_path"]).split("/")[-1][:-len(EXTENSION)] == str(df.iloc[i]["filestem"])
            except:
                print(str(df.iloc[i]["label_path"]).split("/")[-1][:-len(EXTENSION)])
                print(str(df.iloc[i]["filestem"]))
                raise Exception("ERROR")

    print("TEST_PASSED")

    df.to_csv(CSV_PATH)

if __name__ == "__main__":
    main()