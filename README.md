# Mobile Robot Actor-Critic IT2-TSK ADRC Controller

This repository contains a MATLAB simulation for mobile robot trajectory tracking using:

- Kinematic outer-loop tracking control
- IT2-TSK fuzzy actor
- ADRC / ESO inner-loop compensation
- Online actor-critic reinforcement learning
- Publication-quality plotting and figure export

## Main file

- `AC_IT2TSK_ADRC_ActorCritic_Paper.m`

## Features

- Circular reference trajectory tracking
- Disturbance injection after a specified time step
- Online critic update via TD error
- Online actor parameter adaptation
- Automatic export of figures to `figures_paper/`

## How to run

Open MATLAB and run:

```matlab
AC_IT2TSK_ADRC_ActorCritic_Paper
```

## Outputs

The script generates:

- trajectory tracking plots
- velocity tracking plots
- tracking error plots
- actor output plots
- ADRC / ESO plots
- critic TD error and weight evolution plots
- MAE figure

All exported figures are saved in the `figures_paper/` folder.

## Suggested GitHub upload steps

```bash
git init
git add .
git commit -m "Initial commit: mobile robot actor-critic IT2-TSK ADRC"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```
