# One image for every lab: Python 3.13 with all packages pre-installed.
# Your code is NOT copied in: the repo folder is mounted at /workspace,
# so edits in VS Code show up inside the container straight away.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # uvicorn reads this: listen on all interfaces so your browser can reach the app
    UVICORN_HOST=0.0.0.0

RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /workspace
EXPOSE 8000 8001
CMD ["sleep", "infinity"]
