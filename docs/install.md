# Install from scratch

From an empty Ubuntu server to a running, verified server. Every version below is the one this
repository was tested with; newer ones will probably work, but they were not tested.

| What | Tested with |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB (97,887 MiB), SM120 |
| OS | Ubuntu 24.04.5 LTS, kernel 6.8.0 |
| NVIDIA driver | 595.104.02 (open kernel modules) |
| Docker | Engine 29.10.2, Compose 5.8.1 |
| NVIDIA Container Toolkit | 1.20.2 |
| Host | 64 CPU cores, 377 GiB RAM, NVMe disk |

What one server needs:

- **One RTX PRO 6000 Blackwell (96 GB) to itself.** Other processes on the same GPU take memory
  the server counts on; see [settings.md](settings.md#memory).
- **About 84 GiB of host RAM** while it runs (measured).
- **Disk:** 135 GB for the model, 17 GB for the image (plus about as much again for the build),
  6 GB for the compiled kernels of one `CONC` value.
- **Internet access for the build and the downloads**, not at run time.

## 1. NVIDIA driver

Install NVIDIA's driver with the **open kernel modules** (Blackwell GPUs need them), 595 series
or newer, and reboot. Our host runs 595.104.02 from NVIDIA's own installer; NVIDIA's
[driver installation guide](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/)
describes both that and the package route (`nvidia-open` from NVIDIA's CUDA repository). The
CUDA toolkit is inside the image; the host needs only the driver.

Check that every GPU shows up with its 96 GB:

```bash
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
```

## 2. Docker and the NVIDIA Container Toolkit

Docker Engine from Docker's own repository ([docs](https://docs.docker.com/engine/install/ubuntu/)):

```bash
sudo apt install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | sudo tee /etc/apt/sources.list.d/docker.list
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

The NVIDIA Container Toolkit, which lets containers use the GPUs
([docs](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)):

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Check that a container sees the GPUs:

```bash
sudo docker run --rm --gpus all ubuntu nvidia-smi -L
```

## 3. The model

The server was tested with **[jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4](https://huggingface.co/jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4)**,
revision `f24d2b68ff2814f24455ae86717be276619b5664`: jpezzulli's NVIDIA ModelOpt NVFP4 conversion
of [OrcaRouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/OrcaRouter/Qwen3.8-Flash-Next-Uncensored),
which is itself a modification of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).
It keeps the model's MTP layers (unquantized), which the speculative decoding needs, and its own
`chat_template.jinja`, which the server loads. About 135 GB in 220 files; no login is needed.

```bash
sudo apt install -y pipx && pipx install huggingface_hub
sudo mkdir -p /srv/models && sudo chown "$USER" /srv/models
~/.local/bin/hf download jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4 \
  --revision f24d2b68ff2814f24455ae86717be276619b5664 \
  --local-dir /srv/models/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4
ls /srv/models/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4/chat_template.jinja
```

Read the model's license before you use it: the files carry the Qwen Community License 1.0
(see the model card).

Another Qwen3.8-Flash-Next NVFP4 checkpoint should work if it has the `mtp.*` tensors and a
`chat_template.jinja`; Hyperburst's author tests with `RadixArk/Qwen3.8-Flash-Next-NVFP4`. Only
the checkpoint above was tested here.

## 4. Build the image

```bash
git clone https://github.com/jwillberg/qwen3.8-flash-next-rtxpro6000-hyperburst.git
cd qwen3.8-flash-next-rtxpro6000-hyperburst
sudo docker build -t qwen3.8-flash-next-hyperburst:31d982ca5 .
```

The build pulls the pennyroyal base image
(`ghcr.io/jpezzulli/sglang-rtxpro6000`, pinned by digest, about 16 GB), fetches Hyperburst at a
fixed commit and FlashInfer 0.6.17, and makes five changes; the [Dockerfile](../Dockerfile)
explains each one and why. It needs no GPU and takes a few minutes plus the download.

## 5. Configure and start

```bash
cp .env.example .env
openssl rand -hex 32          # put this in .env as HB_API_KEY
nano .env                     # HB_MODEL_DIR, HB_CACHE_DIR, HB_API_KEY, HB_GPU, HB_PUBLISH
mkdir -p /srv/hyperburst-cache && sudo chown 1000:1000 /srv/hyperburst-cache
sudo docker compose up -d
sudo docker compose logs -f   # wait for "Application startup complete"
```

`HB_MODEL_DIR` is the folder from step 3. `HB_CACHE_DIR` keeps the compiled kernels between
starts; the server runs as uid 1000, so it must be writable by that user. `HB_GPU` is the GPU's
index or UUID (`nvidia-smi -L`). `HB_PUBLISH=127.0.0.1:8001` serves only this host; use
`0.0.0.0:8001` to serve the network.

**The first start compiles kernels and captures CUDA graphs: about 16 minutes on our host, more
from an empty cache.** The health check allows 60 minutes. Later starts with the same image and
settings take under a minute. A rebuilt image, or a different `CONC`, compiles again once.

## 6. Check that it works

```bash
KEY=$(grep ^HB_API_KEY= .env | cut -d= -f2)
curl -fsS http://127.0.0.1:8001/health && echo healthy
curl -s http://127.0.0.1:8001/v1/models -H "Authorization: Bearer $KEY"
```

An answer, at the default level (`medium`):

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" -d '{"model": "qwen3.8-flash-next", "max_tokens": 4000,
  "messages": [{"role": "user", "content": "What is 17 + 25? Reply with only the number."}]}'
```

A tool call:

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" -d '{"model": "qwen3.8-flash-next", "max_tokens": 4000,
  "messages": [{"role": "user", "content": "Call sum_values with a=17 and b=25."}],
  "tools": [{"type": "function", "function": {"name": "sum_values", "description": "Add two integers",
    "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    "required": ["a", "b"]}}}]}'
```

The same at `xhigh`: add `"reasoning_effort": "xhigh"` to the body; `usage.reasoning_tokens`
grows several times over. Speed and quality on your own workload: [bench/](../bench/).

## Several GPUs

One server per GPU. Run the same compose file once per GPU, each with its own env file, project
name, port and cache folder:

```bash
cp .env gpu0.env && cp .env gpu1.env   # HB_GPU=0 / 1, HB_PUBLISH=...:8001 / ...:8002,
                                       # HB_CACHE_DIR=/srv/hyperburst-cache-gpu0 / -gpu1
sudo docker compose -p hyperburst-gpu0 --env-file gpu0.env up -d
sudo docker compose -p hyperburst-gpu1 --env-file gpu1.env up -d
```

The compiled kernels are the same for every GPU of this type: copy a warm cache folder
(`cp -a`) to skip the second cold start. Spread requests over the servers with a proxy such as
LiteLLM; see [production.md](production.md).

## Update or roll back

Building a new commit or changing the Dockerfile makes a new image whose first start is cold
(about 16 minutes). Tag each build with its own name, keep the old container stopped instead of
removing it, and roll back by starting the old one:

```bash
sudo docker compose stop          # the new one
sudo docker start <old container>
```
