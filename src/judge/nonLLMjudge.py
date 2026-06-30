import pandas as pd
import re
df = pd.read_csv(r"C:\Users\noobp\OneDrive\Desktop\radiology-research\data\done\clean_table.csv")

# print(df.head())
# print(df.shape)

# print(df.columns)
# print(df.isnull().sum())
# print(df.sample(3))
inp = input("Input a row to judge: ")
row = df.iloc[int(inp)-1]
#print(row)


def get_raw(row):
    findings = len(str(row["findings"])) > 0 and str(row["findings"]).lower() != "nan"
    impression = len(str(row["impression"])) > 0 and str(row["impression"]).lower() != "nan"
    #row["findings"] +
    if findings and impression:
        #print("impression")
        return row["impression"]
    elif findings:
        #print("Findings")
        return row["findings"]
    elif impression:
        #print("impression2")
        return row["impression"]
    
    else:
        return ""

text_raw = get_raw(row)

#flesch area:

def count_syllables(word):


    word = word.lower()
    word = re.sub(r'[^a-z]', "", word)

    if len(word) <= 3:
        return 1
    
    vowels = "aeiouy"
    vowelCount = 0
    prev_vowel = False
    for char in word:
        if char in vowels and not prev_vowel:
            vowelCount += 1
        prev_vowel = (char in vowels)
    if word[len(word)-1:] == "e":
        if vowelCount >= 1:
            vowelCount -= 1

    if vowelCount == 0:
        vowelCount += 1


    return vowelCount

def split_sentences(sentence):
    final = []
    sentences = re.split(r"(?<=[.!?])\s+", sentence)
    for i in range(len(sentences)):
        if sentences[i].strip():
            final.append(sentences[i])
    return final



# test = input("Input a sentence: ")
# word = input("Input a word: ")
# print(split_sentences(test))
# print(count_syllables(word))

def flesch_test(text):
    if not isinstance(text,str) or len(text.strip()) == 0:
        return 0
    sentences = split_sentences(text)
    words = re.findall(r"\b\w+\b", text)

    amt_sentences = max(len(sentences), 1)
    amt_words = max(len(words),1) 
    syllables = 0
    for i in range(len(words)):
        syllables += count_syllables(words[i])

    #calcualte with formnula:

    score = 206.835 - 1.015 * (amt_words / amt_sentences) - 84.6 * (syllables / amt_words)  

    return round(score,3)




###### key terms?

HEALTHY = [
    # normal phrases
    "no acute cardiopulmonary abnormality",
    "no acute pulmonary findings",
    "no acute findings"
    "no acute disease",
    "lungs are clear",
    "within normal limits",
    "normal chest",
    "no focal consolidation",
    "no pneumothorax",
    "no pleural effusion",
    "unremarkable",
    "heart size normal",
]

ACUTE = [
    "pneumothorax",
    "consolidation",
    "edema",
    "infiltrate"
]
NOT_ACUTE = [
    "emphysema",
    "fibrosis",
    "cardiomegaly",
    "nodule",
    "mass",
    "atelectasis"
]

CONTEXT = [
    "opacity",
    "effusion",
    "lesion",
    "fracture"
]

NEGATIVES = ["no", "without", "absence of", "negative for"]


def keyword_presence(text,mode):
    text = text.lower()

    def contains(keywords):
        return any(x in text for x in keywords)

    def sentence_match(text, keywords):
        sentences = re.split(r'[.]\s*', text.lower())
        for sent in sentences:
            for k in keywords:
                if k in sent:
                    if not any(n in sent for n in NEGATIVES):
                        return True
        return False

    healthy = contains(HEALTHY)
    non_acute = sentence_match(text,NOT_ACUTE)
    acute = sentence_match(text, ACUTE)
    # print("HEALTHY:", healthy)
    # print("ACUTE:", acute)
    # print("NOT_ACUTE:", non_acute)
    contradiction = healthy and acute

    if mode == "check":
        if healthy or non_acute or acute:
            return True
    elif mode == "contradiction":
        return contradiction



######################
#print(text_raw)
qualities = {
    "findings":len(str(row["findings"])) > 0 and str(row["findings"]).lower() != "nan",
    "impressions":len(str(row["impression"])) > 0 and str(row["impression"]).lower() != "nan",
    "char_len":len(str(text_raw)),
    "word_len":len(str(text_raw).split()),
    "flesch_score":flesch_test(str(text_raw)),
    "keyword_presence":keyword_presence(str(text_raw),"check"),
    "contradiction":keyword_presence(str(text_raw),"contradiction")
}


# print(qualities)    
# print(row)

print("\n📊 REPORT QUALITY\n")

groups = {
    "Completeness": ["findings", "impressions"],
    "Length": ["char_len", "word_len"],
    "Readability": ["flesch_score"],
    "Keyword Presence": ["keyword_presence", "contradiction"]
}

for group, keys in groups.items():
    print(f"\n🔹 {group}")
    for k in keys:
        print(f"   {k:18} : {qualities[k]}")