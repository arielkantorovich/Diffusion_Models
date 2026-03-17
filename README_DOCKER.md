# Diffusion Models Docker Container

This container includes PyTorch with CUDA support, torchvision, numpy, and matplotlib.

## Build the Image

```bash
docker build -t diffusion_models:latest .
```

Or using docker-compose:
```bash
docker-compose build
```

## Run the Container

### Option 1: Using docker-compose (Recommended)
```bash
# Start the container
docker-compose up -d

# Enter the container
docker-compose exec diffusion_models bash

# Stop the container (keeps data)
docker-compose down
```

### Option 2: Using docker run
```bash
# Start the container with GPU support
docker run -it --rm --gpus all \
  -v $(pwd):/workspace \
  --name Diffusion_Models \
  diffusion_models:latest

# To run in detached mode and enter later:
docker run -d --gpus all \
  -v $(pwd):/workspace \
  --name Diffusion_Models \
  diffusion_models:latest \
  tail -f /dev/null

# Enter the running container
docker exec -it Diffusion_Models bash
```

## Verify Installation

Inside the container, run:
```python
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}')"
```

## Persistent Usage

The container mounts your current directory to `/workspace`, so all your files will persist between container runs.
