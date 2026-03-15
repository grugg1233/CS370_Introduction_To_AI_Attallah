# Metrics from pretraining 
[![Confusion Matrix Pretrained Model No data augmentation](metrics/confusion_matrix.png)](metrics/confusion_matrix.png)

# Example of OOD testing 
[![Video 1 example test ](metrics/results5.jpg)](metrics/results5.jpg)


# Training Dataset
- https://universe.roboflow.com/dronedetectionpitt-nwyps/drone-detection-yhkcr

# Note: The two evaluation videos are unlabeled OOD inputs.  
# Detection counts and confidence values are therefore reported as observational statistics rather than formal accuracy metrics (e.g., mAP or recall).

| Model | Inference Size | Avg Detections per Video | Avg Confidence |
|------|------|------|------|
| best.pt (baseline) | 640 | 345 | 0.5235 |
| finetuned.pt | 640 | 338 | 0.5610 |
| finetuned.pt | 1920 | 863.5 | 0.5518 |

## training regime used

```python 
# pretrain a model for 100 epoch mb size = 32 take the best performer 
    model = YOLO("yolo26n.yaml").load("yolo26n.pt")
    results = model.train(
        data="drone-detection-3/data.yaml",
        batch=32,
        epochs=100,
        imgsz=640,
        device=0
    )
#fine tuning based on observed recall drop when there is a very small positive example (i.e. video 2 )
# the hsv* hyper-parameters are provided by ultralytics and are color distortions that will hopefully drive the model to learn color independent drone features
# the bgr hyper param is also ultralytics data aug that will swap the background and foreground colors with a 0.125 probability of this occuring for any given sample 
# the scale augmentation was introduced to improve robustness to variation in apparent drone size, especially for OOD samples where the drone occupies very few pixels.
    model = YOLO("yolo26n.yaml").load("best.pt")
    results = model.train(
        data="drone-detection-3/data.yaml",
        hsv_h = 0.015,
        hsv_s=0.7, 
        hsv_v=0.4,
        scale=0.5,
        bgr=0.125,
        batch=32,
        epochs=50,
        imgsz=640,
        device=0
    )
```

# parquet defenition : 

data = {
    'video' : pd.Series(dtype="string"), 
    'timestamp' : pd.Series(dtype="int64"), 
    'confidence' : pd.Series(dtype="float32"),
    'Bpred xywh' : pd.Series(dtype="object")
}

Youtube videos sourced 

- https://www.youtube.com/watch?v=DhmZ6W1UAv4&embeds_referring_euri=https%3A%2F%2Faegean.ai%2F

- https://www.youtube.com/watch?v=YrydHPwRelI


Parquet file 1727 rows meaning there were exactly 1727 detections that the finetuned model was able to detect at inference with the following inference hyper parameters

```python
  
   results = model.predict(
      source=in_path,
      imgsz=1920, #this is based on video's sampling size and ended up significatly improving model performance
      conf=0.2,
      stream=True,
      device=0
  )
```

# Detections includes all image detections with bounding boxes in .jpg format


# Model Limitations - Observations 

The Model performs significantly better on Video 1 - smoother & more accurate detections , this is obviously in part because of the fact that video 1 has closer up + clearer
images of the drone. Video 2 performance improved significiantly when I increased the imgsz at inference from 640 (where we trained) to 1920 (imgs sampled from youtube at this resolution)

I also got a small performance jump with some finetuning on the training set with the data-augmentations described above applied.

The model already performed well on the labeled training/validation/test splits. Because the two provided YouTube test videos are unlabeled OOD inputs, improvements reported here are qualitative
rather than benchmark metrics. In particular, the fine-tuned model with larger inference image size produced visibly more consistent detections on Video 2, where the baseline model often failed 
to detect the drone at all.


# Task 1 requirement :  it processes all .mp4 files in a given directory, not just the two test videos.

```python

!pip install python-ffmpeg

import ffmpeg
from pathlib import Path

vids_path = Path("./videos")
vids = list(vids_path.glob("*.mp4"))
out_frames = Path("./data/frames/")
for vid in vids: 
    out_pattern = f"{out_frames}/{vid.stem}_frame_%04d.jpg"
    (
        ffmpeg
        .input(str(vid))
        .filter('fps', fps=5)
        .output(out_pattern)
        .run(overwrite_output=True, quiet=True)
    )
    print( f"{vid} processed into frames" )

```


This makes the assumption that the mp4 has been processed as described in the assignment recommended style i.e. : 

```bash
    yt-dlp -f "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]" \
    -o "drone_video_1.mp4" \
    "https://www.youtube.com/watch?v=DhmZ6W1UAv4"
```


# Parquet File Population and Creation


```python
  import torch
  import pandas as pd
  from ultralytics import YOLO
  from pathlib import Path
  from PIL import Image
  data = {
      'video' : pd.Series(dtype="string"), 
      'timestamp' : pd.Series(dtype="int64"), 
      'confidence' : pd.Series(dtype="float32"),
      'Bpred xywh' : pd.Series(dtype="object")
  }
  df = pd.DataFrame(data)
  
  df.head()
  
  
  model = YOLO("./models/finetuned.pt")
  out_dir = Path("./data/detections/")
  
  vid ="./data/frames/*.jpg"
  in_path = Path(f"{vid}")
  results = model.predict(
      source=in_path,
      imgsz=1920,
      conf=0.2,
      stream=True,
      device=0
  )
  cnt = 0
  for i, r in enumerate(results):
      frame_path = Path(r.path)
      video_name = frame_path.name.split('_frame_')[0] + ".mp4"
      if (r.boxes.cls).size()[0] > 0: 
          if (r.boxes.cls).size()[0] > 1: 
              for c in range((r.boxes.conf).size()[0]):
                  df.loc[cnt] = [video_name,i, r.boxes.conf[c].item(), (r.boxes.xywh).tolist()[c]]
                  cnt+=1
              continue
          df.loc[cnt] = [video_name,i, (r.boxes.conf)[0].item(), (r.boxes.xywh).tolist()[0]]
          cnt+=1
          r.save(filename=f"{out_dir}/resultsVid2_frame{i}.jpg")
  
  
  df.to_parquet('DroneDetectionsAttallah.parquet', engine='pyarrow', compression='snappy')
  print(f"Parquet file {cnt} rows : 'DroneDetectionsAttallah.parquet' created successfully using pandas.")
```

