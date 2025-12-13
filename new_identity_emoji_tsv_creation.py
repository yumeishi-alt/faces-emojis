from PIL import Image, ImageOps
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

def img_to_16x16_grayscale_array(img_path, threshold = 180, pad=2):
    img = Image.open(img_path)
    # first I convert the image to grayscale. Since the pngs have transparent backgrounds which can affect the conversion,
    # I will convert them to RGBA first and composite the image onto a white bacground, then convert to grayscale.
    if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
        alpha = img.convert('RGBA')
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg.convert('L')
    else:
        img = Image.open(img_path).convert('L')
    # then I crop the image to remove excess whitespace
    inv = ImageOps.invert(img)
    bbox = inv.getbbox()
    if bbox:
        img = img.crop(bbox)    

    # I am adding padding along the border so that the image does not touch the sides after resizing.
    img = ImageOps.expand(img, border=pad, fill=255)  
    # then I resize it to 16x16 pixels
    img = img.resize((16, 16), Image.Resampling.LANCZOS) 
    #  from research, Lanczos is ideal for preserving detail in photographic images.
    # While NEAREST is faster, it might not be able to maintain as much detail and accuracy
    # since I drew the PNGs myself (there are some issues with shading due to the pen I used).

    # After resizing, I convert to numpy array and apply threshold (the threshold helps to binarize the image)
    img_array = np.array(img)
    bits = (img_array < threshold).astype(int)
  # during initial core runs, I found that the emojis were inverted. So, I am inverting the bits here.
    bits = np.flipud(bits)
    
    return bits.flatten().tolist()

# now, I will import the pngs
pngs = sorted(glob.glob("new_identity_emojis/*.png")) 

with open("emoji_new_identity_data.tsv", "w") as f:
# I am starting with the header row, including only the emotions columns
    cols = ["_H:\t$Name"]
    cols += [f"%Input[2:{r},{c}]" for r in range(16) for c in range(16)]
    # adding the same shape as the given tsv for 16x16 pixels
    cols[1] = "%Input[2:0,0]<2:16,16>"
    cols += [
        "%Emotion[2:0,0]<2:1,5>", 
        "%Emotion[2:0,1]", 
        "%Emotion[2:0,2]", 
        "%Emotion[2:0,3]", 
        "%Emotion[2:0,4]"
    ]

    f.write("\t".join(cols) + "\n")

    # creating rows for the emojis
    for p in pngs:
        base = os.path.splitext(os.path.basename(p))[0]
        emo = base.split("_")[-1]
        if emo not in EMO_TO_ONEHOT:
            raise ValueError(f"Emotion {emo} not in mapping.")
        bits = img_to_16x16_grayscale_array(p)
        row = ["_D:\t" + base] + list(map(str, bits)) + list(map(str, EMO_TO_ONEHOT[emo]))
        f.write("\t".join(row) + "\n")