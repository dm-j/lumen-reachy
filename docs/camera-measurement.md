# The camera, as measured (2026-12-25, `camtest` + `tools/camera_fit.py`)
* **Delay:** 140 ms from a frame being returned to when it was seen (112 pictures on a sweep; fit error 0.23 degrees, 0.64 with no delay). Applied.
* **Focal length, applied (x1.13 on the lens model, fx about 914 at 1280x720, was 809).** The scene was about 1.5 m away (operator); the camera is
  4.4 cm forward of the head's pivot (SDK), so readings were 3% high: about 930 px of movement per radian on steps that carried on in one direction,
  875 on steps that reversed (probably play between motors and head). The model's distortion adds 1.7% in the middle, hence fx 914.
  Only the middle of the picture was measured: the distortion coefficients and the image centre are Pollen's and unchecked, so bearings near the edges
  are the least trustworthy. A printed chessboard calibration would settle it.
