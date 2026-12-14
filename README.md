# Monte Carlo Localization (MCL) – 2D Robot Simulation

A Python implementation of Monte Carlo Localization (MCL) in a custom autonomous robotics test facility. A mobile robot with an unknown initial pose estimates its position and orientation on a known 2D map using noisy motion inputs and simulated LiDAR measurements.

This project was developed for the **Introduction to Robotics** course in the Computer Engineering program at Istanbul Atlas University. It demonstrates global localization, multimodal particle distributions, and the effect of particle count on localization accuracy.

## Video Demonstration

[Watch the project demonstration on YouTube (Turkish)](https://youtu.be/1DHrctDIv5U)

## Overview

The simulation takes place in a 20 × 20 m robotics test facility with two geometrically similar corridors, stationary robots, and an additional parked robot near the exit of Corridor A. The extra robot acts as an asymmetric landmark that helps the particle filter resolve the ambiguity between the two corridors.

The robot follows a predefined sequence of motion commands. The localization algorithm does not receive the robot's true pose; it uses the known map, motion inputs, and simulated sensor measurements. Ground truth is used to generate the measurements, visualize the actual trajectory, and evaluate estimation error. The project focuses on localization rather than mapping, SLAM, or path planning.

## Methodology

Each particle represents a possible robot pose `(x, y, θ)`, where `θ` is the heading angle. The particle filter approximates the recursive Bayes filter through the following steps:

| Stage | Function | Description |
| --- | --- | --- |
| Initialization | `initialize_particles()` | Samples positions and headings uniformly over the map, excluding the parked robot regions. The initial particle weights are equal. |
| Prediction | `motion_model()` | Propagates each particle using the motion command and independent Gaussian noise in translation and rotation. |
| Correction | `sensor_model()` | Compares measured and predicted LiDAR distances using a Gaussian likelihood. Log-domain weighting and maximum-log subtraction (Log-Sum-Exp stabilization) prevent all weights from underflowing before normalization. |
| Resampling | `resample()` | Uses low-variance (systematic) resampling to select particles according to their normalized weights, with 2% random particle injection to help maintain diversity. |

The simulated LiDAR uses 24 rays covering 360°, with 15° angular spacing and a maximum range of 15 m. Batched ray casting computes the expected distance measurements for each particle. The pose estimate is obtained from the mean particle position and the circular mean of particle headings.

The instructor-provided ray-casting implementation is retained from the course starter code. Its reversed ray ordering is used consistently for both measured and predicted distances and is accounted for in the visualization.

## Simulation Parameters

| Parameter | Default value |
| --- | ---: |
| Map size | 20 × 20 m |
| Particle count | 600 |
| LiDAR rays | 24 |
| Maximum sensor range | 15 m |
| Sensor model standard deviation (`SENSOR_SIGMA`) | 1.1 m |
| Simulated measurement noise standard deviation | 0.12 m |
| Particle motion noise (translation / rotation) | 0.06 m / 0.04 rad |
| Random particle injection | 2% |
| Motion steps | 101 |

`SENSOR_SIGMA` controls the measurement likelihood model's tolerance to range discrepancies; it is distinct from the noise injected into the simulated sensor measurements.

## Simulation Results

### 1. Global Initialization — 600 Particles

The robot starts with an unknown pose. The particles are spread across the map, representing the initial uncertainty. The initial position error is **9.15 m**.

![Global particle distribution at step 0](screenshots/global_particle_distribution.png)

### 2. Multimodal Distribution — Symmetric Corridors

At step 14, similar LiDAR observations support two competing location hypotheses. Corridor A contains 470 particles and Corridor B contains 125. The mean pose estimate lies between the clusters, illustrating why a single point estimate can be misleading before the ambiguity is resolved.

![Multimodal particle distribution at step 14](screenshots/multimodal_distribution.png)

### 3. Successful Localization — 600 Particles

After the robot detects the asymmetric landmark, the incorrect corridor hypothesis loses support. The filter converges near the true robot pose and continues tracking it along the remaining trajectory. At step 101, the final position error is **0.15 m** and the heading error is **0.3°**.

![Successful localization with 600 particles](screenshots/convergence_600_particles.png)

### 4. Insufficient Localization — 200 Particles

Reducing the particle count to 200 results in poorer coverage of the pose space in this particular experiment. The filter fails to converge to the correct pose, yielding a final position error of **4.49 m** and a heading error of **3.5°**.

![Localization failure with 200 particles](screenshots/localization_failure_200_particles.png)

### Experiment Comparison

| Particle count | Sensor sigma | Final position error | Final heading error | Outcome |
| ---: | ---: | ---: | ---: | --- |
| 600 | 1.1 m | 0.15 m | 0.3° | Successful convergence |
| 200 | 1.1 m | 4.49 m | 3.5° | Insufficient convergence |

The robot trajectory and simulated measurements are held constant using a separate random seed for the simulation environment. These results demonstrate the trade-off between particle count, computational cost, and the ability to maintain plausible pose hypotheses. They are specific to the configured map and random seeds; increasing particle count does not guarantee lower error in every run.

## Features

- Custom 2D robotics test facility with symmetric corridors and an asymmetric obstacle.
- Interactive Matplotlib dashboard with start, pause, and reset controls.
- Adjustable particle count and sensor sigma, with a LiDAR visibility toggle.
- Live position and heading errors, simulation step counter, and corridor particle counts.
- Ground-truth and estimated trajectories with a position-error history plot.
- Efficient rendering using blitting when supported by the Matplotlib backend.

## Installation and Usage

Requirements: Python 3, NumPy, and Matplotlib. No external particle-filter libraries are used.

```bash
pip install numpy matplotlib
python mcl_simulation.py
```

Run the script in a local Python environment with a graphical Matplotlib backend. Press **BAŞLAT** (Start) to begin the simulation, **DURAKLAT** (Pause) to pause, or **YENİDEN** (Reset) to reset the experiment. Changing a parameter prepares a new run.

The dashboard and video narration are in Turkish.

## Project Structure

```text
monte-carlo-localization/
├── README.md
├── mcl_simulation.py
└── screenshots/
    ├── global_particle_distribution.png
    ├── multimodal_distribution.png
    ├── convergence_600_particles.png
    └── localization_failure_200_particles.png
```

## Acknowledgements

Developed as part of the Introduction to Robotics course at Istanbul Atlas University. The course starter code provided the batched ray-casting foundation; the MCL implementation, custom map, experimental setup, and dashboard were developed for the project.
