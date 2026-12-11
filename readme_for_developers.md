#### adjustable parameters
* `geometric_shape_detection/detection_settings.py` — Line / Arc / Ellipse detection
  (preprocessing, RANSAC, shape constraints, filled/opening/position, fake-arc filtering)
* `image_recognition/recognition_settings.py` — digit recognition (multi-rule detection),
  similarity (CM) hyper-parameters, classification result keys, and `vic_main`
  runtime defaults (input JSONs, worker count, paths, `VICConfig` defaults)

### others
* The model automatically run in parallelled threads mode 
* there is only Chinese comments in the programme, revise as you need
