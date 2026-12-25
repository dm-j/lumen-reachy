# The camera, as measured (2026-12-25, `camtest` + `tools/camera_fit.py`)
* **Delay:** 140 ms from a frame being returned to when it was seen (112 pictures on a sweep; fit error 0.23 degrees, 0.64 with no delay). Applied.
* **Focal length, 1280x720, not applied yet:** the middle of the picture moves as if fx were about 890 to 960 px; the model in use has 809. Steps that
  reversed direction gave about 900, the others about 960 (play between motors and head would do that). The camera sits forward of the neck's axis, so
  a near scene reads high by about (that offset / scene distance). Needs the scene distance, or a run against something 3 m or more away.
