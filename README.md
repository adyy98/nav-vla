# Nav VLA

**Language-Conditioned Indoor Navigation with Visual Waypoint Planning**

![Demo](assets/demo.gif)

## Features
- Room classification from visual features (color histogram analysis)
- Landmark detection via contour analysis (door, table, fridge, bed, sink)
- Topological navigation graph with Dijkstra path planning
- Language-conditioned goal resolution ("go to the kitchen", "navigate near the fridge")
- Discrete action decoding (FORWARD / TURN_LEFT / TURN_RIGHT / STOP)
- Interactive floor plan visualization with robot animation

## Pipeline
```
Language Instruction ──┐
                       ├→ Goal Resolution → Path Planning → Action Decoding → Navigation
FPV Image ─────────────┘   (keyword match)    (Dijkstra)     (heading diff)    (discrete actions)
```

## Quick Start

### Prerequisites
- Python 3.9+

### Installation
```bash
git clone https://github.com/adyy98/nav-vla.git
cd nav-vla
pip install -r requirements.txt
```

### Run Dashboard
```bash
streamlit run app/ui.py
```

## Docker
```bash
docker build -t nav-vla .
docker run -p 8501:8501 nav-vla
```

## Architecture
```
                    ┌──────────────────┐
                    │  Text Instruction │
                    │  "go to kitchen"  │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Goal Resolution  │
                    │  (keyword match)  │
                    └────────┬─────────┘
                             │
┌───────────────┐   ┌────────▼─────────┐
│  FPV Image    │──▶│  Scene Encoder   │
│  (camera)     │   │  (color hist)    │
└───────────────┘   └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Nav Graph       │
                    │  (Dijkstra)      │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Action Decoder  │
                    │  (heading diff)  │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  FORWARD / TURN  │
                    │  TURN / STOP     │
                    └──────────────────┘
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Scene Encoding | Color Histogram / DINOv2-ready |
| Landmark Detection | Contour Analysis |
| Navigation Graph | Topological + Dijkstra |
| Goal Resolution | Keyword Matching |
| Action Decoding | Heading Difference |
| Frontend | Streamlit |
| Visualization | Matplotlib + OpenCV |

## Project Structure
```
nav-vla/
├── app/
│   ├── __init__.py
│   ├── scene_encoder.py    # Room classification + landmark detection
│   ├── nav_graph.py        # Topological graph + Dijkstra + goal resolution
│   ├── action_decoder.py   # Path → discrete actions
│   ├── visualizer.py       # Floor plan + FPV + action rendering
│   └── ui.py               # Streamlit dashboard (3 tabs)
├── scripts/
│   └── generate_demo.py    # Synthetic demo asset generation
├── tests/
│   ├── __init__.py
│   └── test_navigation.py  # Unit tests for all modules
├── assets/                  # Generated demo visuals
├── Dockerfile
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Testing
```bash
pytest tests/ -v
```

## License
[MIT](LICENSE)
