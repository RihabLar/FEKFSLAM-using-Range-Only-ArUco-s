# Feature-Based EKF SLAM Using Range-Only ArUco Markers

This project implements a **Feature-based Extended Kalman Filter SLAM (FEKF-SLAM)** system for a **TurtleBot** robot.
It allows the robot to **localize itself and build a map** using only **range measurements** from **ArUco markers**.

---

## Overview

The system combines:

* **Odometry** from wheel encoders
* **Heading** from the IMU
* **Range data** from ArUco marker detections

It performs:

1. **Triangulation** – estimates landmark positions after seeing them from different poses.
2. **EKF prediction and update** – refines both the robot and landmark positions.
3. **Mapping** – builds a map as new ArUcos are detected.

---

## Files

* `fekfslam.py` – main SLAM node
* `imu_node.py` – extracts yaw from IMU
* `aruco_range_node.py` – detects ArUcos and publishes their range
* `visualization.launch` – runs RViz visualization

---

## How to Run

1. **Start the ROS nodes**

   ```bash
   rosrun imu_node.py
   rosrun aruco_range_node.py
   rosrun fekfslam.py
   ```

2. **Open RViz for visualization**

   ```bash
   roslaunch fekfslam visualization.launch
   ```

3. **Move the robot**
   Use keyboard or navigation commands to drive the robot and collect ArUco readings.

---

## Results

* Works in both **simulation** (RViz, Stonefish) and **real-world** tests.
* The robot’s estimated path closely matches its real motion.
* Landmark and robot uncertainties decrease as more data is collected.

---

## Future Improvements

* Add **loop closure** to correct long-term drift.
* Add constraints for better triangulation.
* Extend to **outdoor or dynamic environments**.



Would you like me to save it as a ready-to-download `README.md` file?
