# SURV.AI — ML-Powered LiDAR Feature Extraction Platform

Full-stack 3D LiDAR point cloud labeling, Hugging Face `torch-pointcloud` + custom PyTorch CNN segmentation (`KP-FCNN`, `PointNet++`, `VoxelUNet3D`), server-side GPU inference, Open3D/TIN surface meshing, multi-annotator consensus, and civil CAD/DXF vectorization platform (`Edge of Pavement`, `Flowline`, `Back of Curb`, buildings, poles, wires).

## Architecture

- **Frontend (`frontend/`)**: Next.js App Router + React Three Fiber + Custom GLSL Point Cloud Shaders + Zustand + Recharts
- **Backend (`backend/`)**: FastAPI + PyTorch + Open3D + SQLAlchemy + `laspy`/`lazrs` + `ezdxf` + WebSocket streaming

## Fresh Clone Setup

### 1. Backend (FastAPI + PyTorch + Open3D)

First install Python 3.11+ and PyTorch (with CUDA if available, see <https://pytorch.org/get-started/locally/>), then install the backend dependencies:

#### Windows (PowerShell)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000 --reload
```

#### macOS / Linux
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

On first startup, the backend automatically creates `backend/data/` and seeds the demo **Oakridge Ave - Tile 01** corridor in SQLite so the studio loads immediately.

> **Note:** For GPU Hugging Face inference (e.g., `torch-pointcloud/kpfcnn.toronto3d.open3d`) and Open3D 3D Screened Poisson meshing, PyTorch + CUDA + `torch-pointcloud` + `open3d` are required (`pip install -r requirements.txt`).

### 2. Frontend (Next.js Studio)

```bash
cd frontend
cp ../.env.example .env.local   # PowerShell: Copy-Item ..\.env.example .env.local
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) for the overview and [http://localhost:3000/studio](http://localhost:3000/studio) for the 3D LiDAR Studio.

### 3. Docker Compose (Optional: Postgres + Redis + Celery + FastAPI + Next.js)

```bash
docker compose up --build
```
