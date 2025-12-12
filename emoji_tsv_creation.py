from PIL import Image
import numpy as np
import glob, os

# Here, I am creating a mapping from emoji labels to one-hot encoded vectors.
# This will be useful for training the model to recognize emotions from emojis.
# Essentially, I will load and convert PNGs to grayscale, resize them to 16x16 pixels, set thresholds,
# and then one-hot encode the labels and load them into a TSV file for further processing.
# This will become my new input that the model will learn from.

EMO_TO_ONEHOT = {
    "happy": [1, 0, 0, 0, 0],
    "sad": [0, 1, 0, 0, 0],
    "angry": [0, 0, 1, 0, 0],
    "surprised": [0, 0, 0, 1, 0],
    "neutral": [0, 0, 0, 0, 1],
}

def img_to_16x16_grayscale_array(img_path, threshold = 128):
    # first I convert the image to grayscale
    img = Image.open(img_path).convert('L') 
    # then I resize it to 16x16 pixels
    img = img.resize((16, 16), Image.NEAREST) 
    # then, I convert to numpy array and apply threshold (the threshold helps to binarize the image)
    img_array = np.array(img)
    img_array = (img_array < threshold).astype(int)  
    return img_array.flatten().tolist()

# now, I will import the pngs
pngs = sorted(glob.glob("emojis/*.png"))

with open("emoji_data.tsv", "w") as f:
# writing the header row
    cols = ["_H:\t$Name"]
    cols += [f"%Input [2:{r}, {c}]" for r in range(16) for c in range(16)]
    # adding the same shape as the given tsv for 16x16 pixels
    cols[1] = "%Input [2:0, 0]<2:16, 16>"
    cols += [
        "%Emotion [2:0, 0]<2:1, 5>", 
        "%Emotion [2:0, 1]", 
        "%Emotion [2:0, 2]", 
        "%Emotion [2:0, 3]", 
        "%Emotion [2:0, 4]"
    ]
    f.write("\t".join(cols) + "\n")

# creating rows for the emojis
for p in pngs:
    base = os.path.splittext(os.path.basename(p))[0]
    emo = base.split("_")[-1]
    if emo not in EMO_TO_ONEHOT:
        raise ValueError(f"Emotion {emo} not in mapping.")
    bits = img_to_16x16_grayscale_array(p)
    row = ["_D:\t" + base] + list(map(str, bits)) + list(map(str, EMO_TO_ONEHOT[emo]))
    f.write("\t".join(row) + "\n")