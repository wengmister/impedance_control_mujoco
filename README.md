# impedance_control_mujoco
A playground for impedance control in mujoco

Assets adopted from [Mujoco Menagerie](https://github.com/google-deepmind/mujoco_menagerie)

## Compare Cartesian impedance on the xArm7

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
