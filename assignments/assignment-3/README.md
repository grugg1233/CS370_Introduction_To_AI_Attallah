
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
# the scale is the most important here this will help with OOD samples where the drone is too small for the video to detect by forcing the model to train on zoomed in / out labeled examples 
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

# Metrics from pretraining 
[![Confusion Matrix Pretrained Model No data augmentation](metrics/confusion_matrix.png)](metrics/confusion_matrix.png)

# Example of OOD testing 
[![Video 1 example test ](data/detections/results5.jpg)](data/detections/results5.jpg)