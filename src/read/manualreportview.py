import pandas as pd
import re

df = pd.read_csv("../../data/raw/indiana_reports.csv")
# print(df.head())
df = df.rename(columns={
    "uid": "report_id"
})


def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text) 
    text = text.strip()
    

    # text = re.sub(r"\[\*\*.*?\*\*\]", "", text)
    text = re.sub(r"xxx+", "", text, flags=re.IGNORECASE)
    text = " ".join(text.split()) 


    #fix weird punctuation
    text = re.sub(r"\.\s*\.", ".", text)
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text

df["findings"] = df["findings"].apply(clean_text)
df["indication"] = df["indication"].apply(clean_text)
df["impression"] = df["impression"].apply(clean_text)
df["comparison"] = df["comparison"].apply(clean_text)

df.to_csv(r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\done\clean_table.csv", index=False)

# manual view loop
def view_report(i):
    row = df.iloc[i]


    print("\n" + "="*80)
    print(f"REPORT {i}")
    print("="*80)
    
    cols = df.columns

    for j in range(len(cols)):
        col = cols[j]
        val = row[col]

        print(f"\n{col}:\n")
        print(val)

    print("="*80 + "\n")

while True:
    viewing = input("View report no: ")
    print("\n")
    if int(viewing) < len(df):
        view_report(int(viewing))
    else:
        print("Out of bounds")




