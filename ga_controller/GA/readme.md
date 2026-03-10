# Hexapod Locomotion Learning (GA + CPG) -- Isaac Lab

This project trains a hexapod robot to learn **forward walking gaits**
using a combination of:

-   **Central Pattern Generator (CPG)** for rhythmic motion
-   **Genetic Algorithm (CMA‑ES)** for gait parameter search
-   **Isaac Lab / PhysX simulation** for physics and contact dynamics

The goal of the GA stage is **not perfect locomotion**, but to discover
**stable rhythmic gaits** that keep the robot standing and moving.\
Later, **PPO reinforcement learning** can refine these gaits.

------------------------------------------------------------------------

# System Overview

The locomotion controller is composed of four layers:

    Command (g, τ, lift)
            ↓
    CPG oscillator (Hopf oscillator pair)
            ↓
    Mapper (CPG → joint targets)
            ↓
    Joint PD actuators (Isaac Lab articulation)

The GA optimizes the parameters controlling the CPG and mapping.

------------------------------------------------------------------------

# Robot Joint Layout

Each leg has 3 joints:

    base_i      → hip yaw
    shoulder_i  → hip pitch
    elbow_i     → knee

Total controlled joints:

    6 legs × 3 joints = 18 joints

------------------------------------------------------------------------

# CPG Oscillator

The locomotion rhythm is produced by **two coupled oscillators**.

State:

    yA
    yB

Dynamics:

    y' = α(μ − r²)y − ωz
    z' = α(μ − r²)z + ωy

Where:

-   `ω` → oscillation frequency
-   `μ` → amplitude limit
-   `r² = y² + z²`

The oscillators are phase shifted to create alternating leg motion.

------------------------------------------------------------------------

# Mapper (CPG → Joints)

The oscillator output `y` is converted into joint angles:

    hip     = hip0  + A1 * y
    shoulder = knee0 + A2 * swing(y)
    knee     = ankle0 - A3 * swing(y)

where

    swing(y) = (1 + y)/2

This produces a **lifting phase** and **stance phase**.

------------------------------------------------------------------------

# Genome (Parameters Optimized by GA)

Each individual in the population represents a gait parameter vector.

    [
    A1_base,        hip oscillation amplitude
    A2_base,        shoulder amplitude
    A3_base,        knee amplitude

    hip0,           hip offset
    knee0,          shoulder offset
    ankle0,         knee offset

    hip_spread,     left/right asymmetry

    omega_min,      min gait frequency
    omega_max,      max gait frequency

    k_stride,       stride scaling
    k_turn,         turning factor
    k_lift,         vertical lift scaling

    phi_skew_max    phase skew between legs
    ]

Total dimension:

    13 parameters

------------------------------------------------------------------------

# Optimization Algorithm

The project uses **CMA‑ES** (Covariance Matrix Adaptation Evolution
Strategy).

Advantages:

-   Handles continuous parameters well
-   Good for small dimensional search
-   Robust against noise in physics simulation

Population evolution:

    Population
         ↓
    Evaluate gait in simulation
         ↓
    Compute fitness
         ↓
    Update distribution
         ↓
    Sample new genomes

------------------------------------------------------------------------

# Fitness Function

The fitness combines stability and locomotion:

    fitness =
        forward_velocity
      - lateral_drift_penalty
      - orientation_penalty
      - body_contact_penalty

Termination conditions:

    robot falls
    robot rolls
    robot leaves stability band
    body hits ground

------------------------------------------------------------------------

# Important Simulation Parameters

Environment configuration (`hexapod_ga_env_cfg.py`):

    spawn_z = 0.55
    ema_beta = 1.0
    max_joint_step = 1.0
    decimation = 2

These ensure the robot can move freely without excessive filtering.

------------------------------------------------------------------------

# Recommended Actuator Settings

In `HEXAPOD_CFG`:

    stiffness      = 240
    damping        = 20
    effort_limit   = 180
    velocity_limit = 12

These values allow the robot to lift its body and execute visible swing
motions.

------------------------------------------------------------------------

# Running Training

Example command:

``` bash
./isaaclab.sh -p source/hexapod_dev/GA/train_ga.py \
  --gens 5 \
  --popsize 6 \
  --episodes 1 \
  --steps 150 \
  --g 0.65 \
  --tau 0.0 \
  --lift 0.40 \
  --outdir /workspace/isaaclab/ga_runs \
  --device cuda:0 \
  --headless
```

Parameters:

  Parameter   Meaning
  ----------- ------------------
  gens        generations
  popsize     population size
  steps       simulation steps
  g           forward command
  tau         turning command
  lift        leg lift factor

------------------------------------------------------------------------

# Expected Behaviour

After several generations:

-   legs oscillate rhythmically
-   body remains stable
-   robot produces forward motion

The GA stage typically learns:

-   tripod-like gait
-   alternating phases
-   stable stance support

------------------------------------------------------------------------

# Next Stage (Optional)

After GA finds a stable gait:

Use **PPO reinforcement learning** to optimize:

-   velocity tracking
-   energy efficiency
-   terrain robustness

The GA gait becomes the **initial policy prior**.

------------------------------------------------------------------------

# Project Structure

    hexapod_dev/
     ├── GA/
     │    ├── train_ga.py
     │    ├── hexapod_ga_env.py
     │    └── hexapod_ga_env_cfg.py
     │
     ├── controller/
     │    └── mapper.py
     │
     ├── hexapod_task/
     │    └── HEXAPOD_CFG

------------------------------------------------------------------------

# Summary

Pipeline:

    GA
      ↓
    Find stable gait parameters
      ↓
    CPG produces oscillation
      ↓
    Mapper converts oscillation → joint angles
      ↓
    Isaac Lab simulation executes locomotion

The system combines **bio‑inspired locomotion (CPG)** with
**evolutionary optimization (CMA‑ES)** to automatically discover hexapod
walking patterns.
