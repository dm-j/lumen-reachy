# Recognition on the robot

The network detector is used while it answers within 0.9 s. When it is slow or gone, the robot recognises for itself for 10 s and then tries
again, so following and pointing do not depend on the network. Start without `--detector` for the robot's own only.

* Models (not in git; `python tools/fetch_model.py`): YOLOX-Nano for people and COCO's other 79 labels, YuNet and SFace for faces and names.
* The two jobs take turns, one picture each. A picture a search asked for gets both.
* A face names the person box it sits in, for up to 2 s while the head has not turned.
* Known faces: `data/people/<name>/*.json` on the robot, the detector gallery's files without the pictures. It is face data: copied there only
  with the owner's say-so, never committed. Naming someone new goes to the network detector; copy the files again for the robot to learn them.
* Custom labels and anything outside COCO need the network detector; without it Lumen has to look for herself.

Measured on the CM4 (2 threads): YOLOX-Nano 0.26 s, YuNet 0.25 s, SFace 0.2 s per face.
