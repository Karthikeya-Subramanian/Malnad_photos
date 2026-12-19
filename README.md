# Malnad Ultra photo finder

Finds a runner's photos in the Malnad Ultra 2026 SmugMug galleries, about 10,900 photos in total, by **bib number** or **face**. One script: [`find_me.py`](find_me.py).

It downloads and analyses every photo once (about 45 min on an Apple-silicon Mac). After that, finding a person takes about a minute.

## 1. Setup
```bash
conda create -n racephotos python=3.11 -y
conda activate racephotos
pip install requests tqdm pillow opencv-python easyocr insightface onnxruntime   # onnxruntime-gpu on an NVIDIA machine
```
Get a SmugMug API key at <https://www.smugmug.com/app/developer> (sign in, then "Apply for an API key"). Only the **Key** is needed, not the Secret. Save it where the script can find it:
```bash
echo YOUR_KEY > .smugmug_key && chmod 600 .smugmug_key     # or: export SMUGMUG_API_KEY=YOUR_KEY
```

## 2. Download and analyse all photos (once)
```bash
caffeinate -i python find_me.py fetch analyze      # caffeinate keeps the Mac awake (macOS only)
```
- **fetch** lists every gallery in `GALLERIES` (top of the script) through the SmugMug API. It downloads each photo at about 800–1000 px into `data/<gallery>/`.
- **analyze** reads the text on every photo (EasyOCR) and stores face embeddings (InsightFace `buffalo_l`) in `data/`. It uses the GPU automatically: CUDA, or Apple MPS/CoreML on a Mac.

Both steps resume where they left off. Run them again after adding a gallery, and only the new photos are processed.

## 3. Find a person
Put 3–5 photos of the person in a folder. Race photos of them work best. At least one should show **only them**: in group photos, the script uses the face that matches that photo.
```bash
python find_me.py report --bib 1234 --ref ref --out results/me
```
Output in `results/me/`:
- `photos/`: every match, numbered. Bib matches come first, then face matches from best to worst. Files starting with `CHECK_` scored 0.40–0.60 on face alone, so look at them yourself.
- `contact_sheet.html`: thumbnails that link to each photo's SmugMug page, where you can download or buy the full-size version.
- `results.csv`: every photo with its bib match (`tagged` by the photographer, or `read` on the bib) and its face score.

The report prints a face score histogram. Your photos usually score 0.6 or higher, and strangers stay below about 0.35. If there are too many or too few matches, adjust `--face-threshold` (default 0.40).

## Notes
- The photographers tagged most photos with bib numbers (in the SmugMug keywords), so the bib match is the most reliable signal. Face matching finds the untagged photos.
- SmugMug's `!imagesearch` endpoint returned nothing for this account, so the script reads keywords from the full image listing instead.
- The originals in these galleries are only 1024 px on the long side, so a larger copy doesn't exist anywhere.
- These were tried and dropped because they mostly flagged other people: outfit matching (many runners wore similar clothes), nearby frames, and partial bib reads.
