# impedance_control_mujoco
A playground for impedance control in mujoco

Assets adopted from [Mujoco Menagerie](https://github.com/google-deepmind/mujoco_menagerie)

## Compare Cartesian impedance on the xArm7

The baseline, natural-inertia and shaped-inertia controllers use the same stiffness and damping gains. Watch how far each wrist moves under a 20 N push at extended reach, then compare the contact forces as the tool wipes a figure eight on a 12° plate.

[![Three synchronized xArm7 simulations showing wrist deflection during a push and normal force during a wipe](notes/results/xarm-comparison.gif)](https://wengmister.github.io/assets/images/project_images/impedance-control/xarm-comparison.mp4)

[Watch the full-resolution video (MP4, 15 s)](https://wengmister.github.io/assets/images/project_images/impedance-control/xarm-comparison.mp4) · [Compare the measurements](notes/CARTESIAN_COMPARISON.md#saved-measurements)

With shaped inertia, the tool deflected 17.5 mm under the push and ended about 1 mm from its starting point. During the wipe, shaping inertia reduced tangential RMS error by 27% and increased peak normal force by 30% relative to the baseline.

### Run the comparison

Use the project root and [uv](https://docs.astral.sh/uv/). Only the xArm7 assets are needed.

```bash
git submodule update --init --depth 1 mujoco_menagerie
uv sync --locked
uv run python -m unittest discover -s tests -v
uv run python -m impedance_playground.benchmark
uv run python -m impedance_playground.benchmark --ideal
```

Both benchmark commands run headlessly on the CPU. They save traces, a summary, the configuration and a plot under `runs/stock` or `runs/ideal`. The second command removes joint damping and friction loss. The contact model and actuator limits stay active.

To watch an individual trial or use the original xArm viewer, run one of these commands with a graphical display.

```bash
uv run python -m impedance_playground.benchmark --view --task wipe --controller shaped
uv run python -m impedance_playground.xarm_control --space task --mode ee_traj --controller natural
```

Choose `baseline`, `natural` or `shaped`. See the [experiment guide and results](notes/CARTESIAN_COMPARISON.md) for the equations, trial definitions and measured errors.

## Trajectory tracking with impedance    
![impedance](https://github.com/user-attachments/assets/2ecda5ec-4b9e-4a61-971b-268b8af3dc68)

### With null space freedom    
![null_space](https://github.com/user-attachments/assets/4b744fce-22df-49fd-a8ba-3174b45025f5)


## Bilateral teleop with same kinematics    
And haptic feedback    
![bilateral](https://github.com/user-attachments/assets/0e1d10a9-fc05-44ab-8fbd-3f9f61995c6a)

## Bilateral teleop with similar kinematics
Similar enough such that joint space impedance control still works    
![bilateral_diff](https://github.com/user-attachments/assets/cfbbccd0-c0c4-4a2a-b9c9-2b5cbb31ebb7)

## Bilateral teleop with different kinematics    
via EE proxy tracking    
![bilateral_diff_kin](https://github.com/user-attachments/assets/43ac3c25-12f3-45d4-880d-222b96a2e9d6)

## Admittance control via EE FT Sensor
EE Wrench -> EE twist    
![xarm_admittance](https://github.com/user-attachments/assets/be27fbae-f346-4626-ad42-c314be90ce6a)
