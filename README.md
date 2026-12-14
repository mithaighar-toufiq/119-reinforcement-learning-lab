# #119 Reinforcement Learning Lab — Advanced

Train a real Q-learning agent live in a gridworld, in one offline HTML file. It starts knowing nothing and learns — by trial and error alone — to reach the goal and avoid the pits.

**Built by MITHAIGHAR TOUFIQ**

## What it is

Project #119 of the TOUSI 152-project build (Advanced level). A tabular Q-learning implementation with ε-greedy exploration, exactly the algorithm from Sutton & Barto, running in the browser with full controls and visualisation.

## Features

- **Gridworld** (9×9): start, goal (+100), pits (−50, terminal), walls (bump = −5, stay put), −1 per step so shorter paths win, 200-step episode cap.
- **Real Q-learning**: `Q(s,a) <- Q(s,a) + α[r + γ·max Q(s′,a′) − Q(s,a)]`, updated on every step. Nothing is pre-programmed — the route is discovered.
- **Controls**: learning rate α, discount γ, exploration ε (sliders with plain-language explanations), optional ε decay (×0.995 per episode, floor 0.02), and a random seed so runs are reproducible.
- **Training modes**: live animated training at 4 speeds, or fast batch training (100 / 500 episodes instantly).
- **Learning evidence**: episode/step/goal/pit counters, average reward of the first 50 vs last 50 episodes, and a canvas reward-per-episode chart with a 20-episode moving average.
- **Policy arrows** showing the greedy action in every cell, plus a toggleable **Q-value heatmap** (best-action value per cell).
- **Greedy test**: runs the learned policy with ε = 0 and learning disabled, reporting outcome, steps, and reward — without disturbing training statistics.
- **World editor**: place walls, pits, goal, and start by clicking cells, with validation (goal/start can't be overwritten or erased; they must be moved). Editing resets learning, because old knowledge may be wrong in a new world.
- **Persistence**: Q-table, layout, parameters, stats, and reward history are saved in `localStorage`.

## How to run

Open `index.html` in any modern browser (`file://` works, no server or internet needed).

Suggested experiment: press **Train 500 episodes** and compare "Avg reward (first 50)" with "(last 50)", then **Test greedy policy**. Then wall off the learned route, retrain, and watch it find another way. Try ε = 0 from scratch to see why exploration matters, and γ = 0 to see a short-sighted agent fail.

## Architecture

- One self-contained `index.html`: inline CSS/JS, inline SVG logo, zero external references.
- Q-table is a 9×9×4 array; the environment is a pure step function over the layout.
- Seeded RNG (mulberry32) makes training reproducible for a given seed and parameter set.
- Chart drawn on `<canvas>` with a null-context guard; core logic exposed as `window.RLApp` for testing.
- State mirrored to `localStorage` under `tousi119-rl-lab-v1`.

## Tech

HTML5, CSS3, vanilla JavaScript, Canvas 2D, `localStorage`. No libraries, no CDN, no fonts, no images.

## Honest limits

- **Tabular Q-learning** only works because the world is tiny (81 states). It does not scale to large or continuous state spaces — that is what function approximation / deep RL (DQN etc.) is for, and it is not implemented here.
- The environment is fully observable, deterministic, and stationary; real RL problems are usually none of those.
- Learning speed depends on parameters: bad α/ε/γ choices can make it learn slowly or not at all. That is a feature of the lab, but it means "it didn't learn" usually means "check the hyperparameters".
- If you wall the goal off completely, the agent can never reach it — it will just learn to avoid pits. The editor allows this on purpose.
- Progress is per-browser `localStorage`; clearing site data resets the lab.

---

Built by MITHAIGHAR TOUFIQ
