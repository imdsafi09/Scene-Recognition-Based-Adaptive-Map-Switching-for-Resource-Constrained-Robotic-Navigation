# ADAMS: scene recognition-based adaptive map switching

A robot doesn't need a 3D map everywhere. In a corridor a 2D map is enough and much cheaper; on stairs or a ramp it isn't. **ADAMS** (Adaptive 2D/3D Map Switching) recognizes the kind of place the robot is in from its camera and switches between a 2D and a 3D map to match.

This repository holds the scene recognition network (**SwiftSceneNet**) and the ROS 2 nodes for the paper:

> M. Imad and S. Y. Shin, "Scene recognition-based adaptive map switching for resource-constrained robotic navigation", *Engineering Applications of Artificial Intelligence*, vol. 177, 115005, 2026. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0952197626012881) | [doi:10.1016/j.engappai.2026.115005](https://doi.org/10.1016/j.engappai.2026.115005)

![The ADAMS framework](media/architecure.png)

## How it works

1. **SwiftSceneNet** sorts each camera image into one of eight scenes: corridor, elevator, entrance, hall, outdoor, ramp, room or stairs.
2. **The switching node** picks the 3D map for ramps, stairs and outdoor areas, and the 2D map for everything else.
3. **When the network hesitates** between ramp and corridor, the robot's pitch from the IMU decides.

![The SwiftSceneNet network](media/figure2.png)

## Repository contents

| Path | What it does |
|---|---|
| `SwiftSceneNet/` | The network: dataset split, training, testing, prediction, and a ROS 2 node |
| `semantic_switcher_node.py` | ROS 2 node that switches between the 2D and 3D map |
| `ouster_cloud_filter/` | ROS 2 package that crops and thins the LiDAR cloud |
| `results_analysis/scripts/` | Plotting scripts for the paper's figures |

## Setup

```bash
git clone https://github.com/imdsafi09/Scene-Recognition-Based-Adaptive-Map-Switching-for-Resource-Constrained-Robotic-Navigation.git adams
cd adams/SwiftSceneNet
pip install -r requirements.txt
```

The ROS 2 nodes were written for ROS 2 Humble and also need:

```bash
sudo apt install ros-humble-cv-bridge ros-humble-sensor-msgs ros-humble-nav-msgs ros-humble-std-msgs
```

## Data and trained models

| What | Where |
|---|---|
| Scene dataset made for ADAMS (9 GB) | [Google Drive](https://drive.google.com/drive/folders/1o2SohIb9-kcFHKd12FB5N1knYl1Iqf7S?usp=sharing) |
| Trained models and results | [Google Drive](https://drive.google.com/drive/folders/1_IEBjXOqe2-ol9SJyqW72rOjJLYKJebH?usp=sharing) |
| AIDER, aerial emergency scenes | [version 1](https://zenodo.org/records/3888300), [version 2](https://zenodo.org/records/10891054) |

Use the trained models from Google Drive. The files in `SwiftSceneNet/out_scenenet_rgb/` come from a short 5-epoch run and only show what training produces.

## Training and testing the network

Run these from the `SwiftSceneNet` folder.

**1. Split the data.** Start with one folder per class:

```text
dataset/
├── Corridor/
├── Elevator/
├── Entrance/
└── ...
```

```bash
python3 split_dataset.py --src ./dataset --val-ratio 0.2 --copy
```

This creates `dataset/train/` and `dataset/val/`. Without `--copy` the images are moved instead of copied.

**2. Train:**

```bash
python3 train.py --data_root ./dataset --out_dir ./out_scenenet --epochs 50 --batch_size 64
```

The best weights are saved as `best_ema.pt`, next to a `meta.json` with the class names.

**3. Test on the validation images:**

```bash
python3 test_scenenet_rgb.py \
  --data_root ./dataset \
  --weights ./out_scenenet/best_ema.pt \
  --img_size 224 --batch_size 64 \
  --save_csv ./out_scenenet/val_predictions.csv
```

**4. Predict on your own images:**

```bash
python3 predict_images.py \
  --images ./my_images \
  --weights ./out_scenenet/best_ema.pt \
  --img_size 224 \
  --save_csv ./out_scenenet/predictions.csv \
  --copy_to ./out_scenenet/sorted_by_scene
```

Testing and prediction read the class names from `meta.json`, so keep it in the same folder as the weights. If you only have the weights of a model trained on the ADAMS scenes, create it yourself:

```json
{"classes": ["Corridor", "Elevator", "Entrance", "Hall", "Outdoor", "Ramp", "Room", "Stairs"]}
```

## Running on a robot (ROS 2)

### Scene recognition

```bash
cd SwiftSceneNet
python3 swift_scenenet_node.py --ros-args \
  -p weights_path:=./out_scenenet/best_ema.pt \
  -p image_topic:=/camera/camera/color/image_raw \
  -p use_gpu:=true
```

| Topic | Type | Content |
|---|---|---|
| `/scene/label` | `std_msgs/String` | Scene, confidence and timing, as text to read |
| `/scene/probabilities` | `std_msgs/String` | Probability of every scene, as JSON |
| `/scene/annotated` | `sensor_msgs/Image` | The camera image with the result drawn on it |

### LiDAR filter

```bash
mkdir -p ~/ros2_ws/src
cp -r ouster_cloud_filter ~/ros2_ws/src/        # from the repository's top folder
cd ~/ros2_ws
colcon build --packages-select ouster_cloud_filter
source install/setup.bash
ros2 run ouster_cloud_filter cloud_filter_node
```

It reads `/ouster/points` and publishes the cropped, thinned cloud on `/filtered_points`.

### Map switching

From the repository's top folder:

```bash
python3 semantic_switcher_node.py --ros-args \
  -p scene_topic:=/scene/name \
  -p scene_type:=string
```

| | Topic | Type |
|---|---|---|
| Reads | `scene_topic` | `std_msgs/String`: only the scene's name, such as `ramp` |
| Reads | `/imu/data`, `/map`, `/ouster/points` | IMU, 2D map, 3D cloud (names can be changed with parameters) |
| Publishes | `/adams/mode` | `2D` or `3D` |
| Publishes | `/semantic_map` or `/semantic_points` | The map or cloud for the current mode |

To try it without a robot, send it a scene by hand and watch the mode change:

```bash
ros2 topic echo /adams/mode                                                  # in one terminal
ros2 topic pub --once /scene/name std_msgs/msg/String "{data: corridor}"     # in another
ros2 topic pub --once /scene/name std_msgs/msg/String "{data: ramp}"
```

> **Connecting the two nodes:** `/scene/label` contains extra text (`Ramp (id=5, p=0.93) | ...`), which the switching node doesn't understand. It needs a topic that carries only the name, for example from a small node that takes the most likely scene from `/scene/probabilities`.

## Results

Reported in the paper, from simulated and real-world tests:

| Measure | Result |
|---|---|
| Scene recognition (F1), ADAMS scene dataset | 98.2 % |
| Scene recognition (F1), AIDER version 2 | 96.5 % |
| Recognition speed | 25 frames per second |
| CPU use, compared with OctoMap | 32 % lower |
| Memory use, compared with OctoMap | 65.7 % lower |
| Memory use, compared with 3D SLAM | 58.2 % lower |
| Average displacement error | 0.06 m |

![Hybrid mapping with ADAMS](media/Picture3.png)

## Citation

```bibtex
@article{IMAD2026115005,
  title    = {Scene recognition-based adaptive map switching for resource-constrained robotic navigation},
  author   = {Muhammad Imad and Soo Young Shin},
  journal  = {Engineering Applications of Artificial Intelligence},
  volume   = {177},
  pages    = {115005},
  year     = {2026},
  issn     = {0952-1976},
  doi      = {10.1016/j.engappai.2026.115005},
  url      = {https://www.sciencedirect.com/science/article/pii/S0952197626012881},
  keywords = {Adaptive mapping, Scene recognition, Hybrid convolutional neural network-transformer, Autonomous navigation, Sensor fusion, Robotics}
}
```

## License

[MIT](LICENSE)
