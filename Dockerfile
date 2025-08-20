# syntax=docker/dockerfile:1

FROM python:3.12-slim

# Avoid interactive prompts and set Python defaults
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install system dependencies (git optional, tzdata for timezones)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ca-certificates \
    tzdata \
    git \
 && rm -rf /var/lib/apt/lists/*

# Create a non-root user
ARG USERNAME=appuser
ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} ${USERNAME} && \
    useradd -m -s /bin/bash -u ${UID} -g ${GID} ${USERNAME}

# Workdir where your project will be mounted
WORKDIR /workspace

# Copy only requirements to leverage Docker layer caching
COPY requirements.txt /tmp/requirements.txt

# Install Python dependencies
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r /tmp/requirements.txt

# Expose Jupyter port
EXPOSE 8888

# Environment variables to control Jupyter auth
# Provide values via compose: JUPYTER_TOKEN or JUPYTER_PASSWORD (argon2 hash recommended)
ENV JUPYTER_TOKEN="" \
    JUPYTER_PASSWORD="" \
    PYTHONPATH="/workspace:${PYTHONPATH}"

# Switch to non-root user
USER ${USERNAME}

# Default command: start JupyterLab
CMD ["bash", "-lc", "jupyter lab --ServerApp.ip=0.0.0.0 --ServerApp.port=8888 --ServerApp.open_browser=False --ServerApp.token=\"$JUPYTER_TOKEN\" --ServerApp.password=\"$JUPYTER_PASSWORD\" --NotebookApp.allow_origin='*' --ServerApp.root_dir=/workspace"]
