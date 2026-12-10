# Hand Geometry Recognition

Recognizes people from the shape of their hand. Enroll people from photos, then
check new photos to see if the hand belongs to an enrolled person or is unknown.
Shows FAR and FRR, and the threshold can be changed in the app.

## Files

- `gui.py` – the app window (run this)
- `hand_geometry.py` – the recognition code
- `data/enroll/<name>/` – enrollment photos, one folder per person
- `data/inputs/<name>/` and `data/inputs/unknown/` – test photos

## How to run

```
pip install -r requirements.txt
python gui.py
```

## How to use

1. Click **Rebuild all from data/enroll folders** to enroll everyone.
2. Click **Evaluate labeled inputs** to see FAR, FRR and the graph.
3. Move the **threshold** slider to see how FAR and FRR change.
4. Click **Check one image** to test a single photo.

## How it works

Each photo is resized, the hand is cut out with GrabCut, and 8 shape features are
measured (area, perimeter, aspect ratio, circularity, solidity, extent, number of
finger gaps, deepest finger gap). A person's template is the average of their
enrollment photos. A new hand is matched to the closest template, and it is
accepted only if the distance is below the threshold.

- **FAR** = unknown people wrongly accepted ÷ all unknown photos
- **FRR** = enrolled people wrongly rejected ÷ all enrolled-people test photos