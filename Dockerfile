FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime
WORKDIR /workspace
COPY requirements.txt .
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 portaudio19-dev && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "chat_daemon.py"]
