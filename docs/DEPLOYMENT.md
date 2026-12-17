# Thai Sign Language Recognition: Deployment Guide

An overview of the whole system, from data collection to production, and a step-by-step guide to the
single-server AWS EC2 deployment it was built for. Values specific to a real deployment are shown as
placeholders such as `<your-domain>`, `<PUBLIC_IP>` and `<your-key>`.

## 1. Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline pipeline (Jupyter notebooks, ml/notebooks/)"]
        A[data_collection_tool.ipynb<br/>record clips + quality check] --> B[feature_extraction_pipeline.ipynb<br/>MediaPipe -> keypoints .npz]
        B --> C[data_preparation_pipeline.ipynb<br/>label encoding, split, augmentation]
        C --> D[model_training_evaluation.ipynb<br/>train LightGBM + 1D-CNN]
        D --> E[webcam_inference.ipynb<br/>local webcam test]
    end

    D -->|copy model files| F

    subgraph AWS["AWS EC2 (ap-southeast-1)"]
        F[backend/models/<br/>final_cnn_model.pth, scaler, class_mapping]
        G[Docker container<br/>FastAPI + WebSocket + MediaPipe + model<br/>127.0.0.1:8000]
        H[Caddy<br/>reverse proxy + automatic TLS<br/>:80 / :443]
        F --> G
        H -->|proxy /ws/infer, /health, /classes| G
        H -->|serve static files| I[frontend/<br/>index.html + js/ + css/]
    end

    J[Browser: user's camera] <-->|wss:// JPEG frames<br/>JSON status / predictions| H
    K[DNS: your-domain] -.->|A record| AWS
```

**Key design choice:** the browser only sends raw frames. MediaPipe, gesture-boundary detection, feature
engineering and model inference all run **on the server**. The alternative, running MediaPipe in the browser and
sending only keypoints, would cut bandwidth but needs a heavy client-side library; this way the client stays thin.

## 2. Repository layout

```
thai-sign-language-recognition/
├── backend/                 the deployed service (FastAPI + WebSocket, Docker)
│   ├── app/                 main.py, config.py, model.py, pipeline.py, gesture.py, session.py
│   ├── models/              deployed model files (copied from ml/output/)
│   ├── scripts/             stream_video.py: stream a video file to the server (no camera or browser needed)
│   ├── tests/               pytest (state machine, REST + WebSocket API)
│   └── Dockerfile, requirements.txt, requirements-dev.txt, .env.example, README.md
├── frontend/                web UI (vanilla JS modules); Caddy serves it directly in production
│   ├── index.html, css/, js/   js/config.js is the one place to set the backend URL
│   └── Dockerfile, templates/  nginx image for docker compose (static files + API proxy)
├── ml/
│   ├── notebooks/           data collection → feature extraction → preparation → training → webcam demo
│   ├── data/                raw videos, one folder per class (not in the repository)
│   ├── output/              features, prepared splits, models/, models_archive/
│   └── requirements.txt     notebook dependencies (GUI OpenCV, Jupyter)
├── deploy/Caddyfile         reverse proxy + automatic TLS + static hosting
├── docs/                    DEPLOYMENT.md (this file), DATA.md
└── docker-compose.yml       run backend + frontend locally with one command
```

**`opencv-python` vs `opencv-python-headless`:** the notebooks (`ml/requirements.txt`) need the GUI build,
because `webcam_inference.ipynb` and `data_collection_tool.ipynb` open windows with `cv2.imshow`. The server
(`backend/requirements.txt`) uses the headless build, since it has no display. The two packages conflict, so use
**two separate virtual environments**.

## 3. Deployed model

From `ml/output/models/results_summary.json` (5-fold cross-validation, 828 clips, 26 classes):

| Model | Accuracy | Notes |
|---|---|---|
| **1D-CNN** (deployed) | **90.1% ± 3.2%** | 2 Conv1d layers (48/96 channels) + global average pooling on the 264-dim compact features (hand positions and velocities, hand-to-face and hand-to-hand distances, hand angles) |
| LightGBM | 84.4% ± 3.0% | statistics (mean/std/min/max/median) of the same features |

How it got there: first baseline 25.3% (572 raw features) → several architectures tried (attention and BiLSTM
did not help) → **compact feature set** (37.5%) → **hyperparameter tuning** (44.4%) → **more data, 828 clips**
(90.1%, the deployed model). The amount of data mattered far more than model complexity.

## 4. Reference setup

| Item | Value |
|---|---|
| Public URL | `https://<your-domain>` |
| AWS access | dedicated IAM user with a least-privilege EC2 policy (section 5.1) |
| Region | `ap-southeast-1` (Singapore); any region works |
| EC2 instance | t3.medium, Amazon Linux 2023 |
| Elastic IP | attached to the instance so the address never changes |
| Security group | inbound 80 and 443 from anywhere; 22 from the administrator's IP only |
| SSH key | `<your-key>.pem`, kept in `~/.ssh/` and never committed |
| DNS | A record (e.g. DuckDNS) → Elastic IP |
| TLS | Let's Encrypt via Caddy (automatic issue and renewal) |
| Container | `sign-lang-server`, listening on 127.0.0.1:8000 only, `--restart unless-stopped` |
| Reverse proxy | Caddy as a systemd service (`caddy.service`), enabled on boot |

**Approximate cost:** about $40–45/month running 24/7. Most of it is the t3.medium (~$33–37); EBS is ~$2–3 and the
public IPv4 address ~$3.6. Bandwidth costs almost nothing: inbound video is free and the server only sends back
small JSON messages.

## 5. Deploy from scratch

### 5.1 IAM

Create an IAM user just for this deployment (don't use the root account or a general-purpose key) and attach:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Sid": "EC2DeploymentActions",
    "Effect": "Allow",
    "Action": [
      "ec2:DescribeVpcs", "ec2:DescribeSubnets", "ec2:DescribeImages",
      "ec2:DescribeInstances", "ec2:DescribeInstanceTypes", "ec2:DescribeSecurityGroups",
      "ec2:DescribeKeyPairs", "ec2:DescribeAddresses", "ec2:CreateSecurityGroup",
      "ec2:AuthorizeSecurityGroupIngress", "ec2:CreateKeyPair", "ec2:RunInstances",
      "ec2:CreateTags", "ec2:AllocateAddress", "ec2:AssociateAddress",
      "ec2:StopInstances", "ec2:StartInstances", "ec2:TerminateInstances", "ec2:ReleaseAddress"
    ],
    "Resource": "*",
    "Condition": { "StringEquals": { "aws:RequestedRegion": "ap-southeast-1" } }
  }]
}
```

Then run `aws configure` with this user's access key.

### 5.2 Network and security group

```bash
export AWS_DEFAULT_REGION=ap-southeast-1
VPC_ID=$(aws ec2 describe-vpcs --filters "Name=isDefault,Values=true" --query "Vpcs[0].VpcId" --output text)
SUBNET_ID=$(aws ec2 describe-subnets --filters "Name=vpc-id,Values=$VPC_ID" "Name=default-for-az,Values=true" --query "Subnets[0].SubnetId" --output text)
AMI_ID=$(aws ec2 describe-images --owners amazon --filters "Name=name,Values=al2023-ami-2023.*-x86_64" "Name=state,Values=available" --query "sort_by(Images,&CreationDate)[-1].ImageId" --output text)

SG_ID=$(aws ec2 create-security-group --group-name sign-lang-inference-sg \
  --description "Thai Sign Language inference server" --vpc-id "$VPC_ID" --query "GroupId" --output text)
for port in 80 443; do
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" --protocol tcp --port "$port" --cidr 0.0.0.0/0
done
# SSH only from your current public IP
MY_IP=$(curl -s https://checkip.amazonaws.com)
aws ec2 authorize-security-group-ingress --group-id "$SG_ID" --protocol tcp --port 22 --cidr "$MY_IP/32"
```

Port 8000 is never opened: the backend listens on 127.0.0.1 and Caddy reaches it locally.

### 5.3 Key pair and instance (user data installs Docker)

```bash
aws ec2 create-key-pair --key-name <your-key> --query "KeyMaterial" --output text > ~/.ssh/<your-key>.pem
chmod 400 ~/.ssh/<your-key>.pem

cat > /tmp/user_data.sh << 'EOF'
#!/bin/bash
dnf update -y
dnf install -y docker git
systemctl enable --now docker
usermod -aG docker ec2-user
EOF

INSTANCE_ID=$(aws ec2 run-instances --image-id "$AMI_ID" --instance-type t3.medium \
  --key-name <your-key> --security-group-ids "$SG_ID" --subnet-id "$SUBNET_ID" \
  --block-device-mappings '[{"DeviceName":"/dev/xvda","Ebs":{"VolumeSize":20,"VolumeType":"gp3"}}]' \
  --user-data file:///tmp/user_data.sh \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=sign-lang-inference}]' \
  --query "Instances[0].InstanceId" --output text)

aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
ALLOC_ID=$(aws ec2 allocate-address --domain vpc --query "AllocationId" --output text)
aws ec2 associate-address --instance-id "$INSTANCE_ID" --allocation-id "$ALLOC_ID"
aws ec2 describe-addresses --allocation-ids "$ALLOC_ID" --query "Addresses[0].PublicIp" --output text
```

### 5.4 Build and run the backend (on EC2)

```bash
# On your machine, from the repository root: copy backend, frontend and the Caddyfile to the instance
ssh -i ~/.ssh/<your-key>.pem ec2-user@<PUBLIC_IP> "mkdir -p ~/sign-lang-app"
scp -i ~/.ssh/<your-key>.pem -r backend frontend deploy ec2-user@<PUBLIC_IP>:~/sign-lang-app/

# On the instance: configure, build and run
ssh -i ~/.ssh/<your-key>.pem ec2-user@<PUBLIC_IP>
cd ~/sign-lang-app/backend
cp .env.example .env
# Important: set ALLOWED_ORIGINS=https://<your-domain> in .env. The default allows only localhost,
# so without it browsers cannot open the WebSocket.
sudo docker build -t sign-lang-inference .
sudo docker run -d --name sign-lang-server --restart unless-stopped --env-file .env \
  -p 127.0.0.1:8000:8000 sign-lang-inference
curl http://localhost:8000/health   # should return {"status": "ok", ...}
```

### 5.5 Caddy (TLS, reverse proxy, static hosting)

```bash
# On the instance
curl -sL "https://caddyserver.com/api/download?os=linux&arch=amd64" -o /tmp/caddy
chmod +x /tmp/caddy && sudo mv /tmp/caddy /usr/local/bin/caddy

# The Caddyfile is in the repository at deploy/Caddyfile: replace your-domain.example.com with your domain.
# Caddy serves the static files from ~/sign-lang-app/frontend and proxies /ws/infer, /health and /classes to
# the backend. Page and API share one origin, so frontend/js/config.js can keep BACKEND_WS_URL = "".
sudo mkdir -p /etc/caddy
sed "s/your-domain.example.com/<your-domain>/" ~/sign-lang-app/deploy/Caddyfile | sudo tee /etc/caddy/Caddyfile > /dev/null

sudo tee /etc/systemd/system/caddy.service > /dev/null << 'EOF'
[Unit]
Description=Caddy
After=network.target

[Service]
ExecStart=/usr/local/bin/caddy run --environ --config /etc/caddy/Caddyfile
ExecReload=/usr/local/bin/caddy reload --config /etc/caddy/Caddyfile
TimeoutStopSec=5s
Restart=on-failure
User=root

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now caddy
```

**Point DNS at the Elastic IP before starting Caddy.** Let's Encrypt verifies the domain by connecting to that
address (HTTP or TLS-ALPN), so the certificate can't be issued until DNS resolves to it. Check that
`dig +short <your-domain>` returns the Elastic IP before running `systemctl enable --now caddy`.

## 6. Configuration

All backend settings are listed in `backend/.env.example` and explained in
[backend/README.md](../backend/README.md#configuration). For production the important ones are:

| Variable | Set to |
|---|---|
| `ALLOWED_ORIGINS` | `https://<your-domain>` (plus any other frontend origin) |
| `MAX_CONCURRENT_SESSIONS` | what a load test shows the instance can handle (default 8) |
| `MODEL_COMPLEXITY` | `1` (matches training); `0` only if the CPU can't keep up |

Gesture timing (`VELOCITY_START_PER_SEC`, `STOP_PATIENCE_SEC`, ...) is in seconds and works at any client frame
rate, so the defaults rarely need changing.

## 7. Operations

```bash
SSH="ssh -i ~/.ssh/<your-key>.pem ec2-user@<PUBLIC_IP>"

# Logs of the container and of Caddy
$SSH "sudo docker logs -f sign-lang-server"
$SSH "sudo journalctl -u caddy -f"

# Deploy new code or a new model
scp -i ~/.ssh/<your-key>.pem -r backend/app backend/models ec2-user@<PUBLIC_IP>:~/sign-lang-app/backend/
scp -i ~/.ssh/<your-key>.pem -r frontend/index.html frontend/css frontend/js ec2-user@<PUBLIC_IP>:~/sign-lang-app/frontend/
$SSH "cd ~/sign-lang-app/backend && sudo docker build -t sign-lang-inference . && \
      sudo docker stop sign-lang-server && sudo docker rm sign-lang-server && \
      sudo docker run -d --name sign-lang-server --restart unless-stopped --env-file .env \
        -p 127.0.0.1:8000:8000 sign-lang-inference"

# Save money while it's not needed (a stopped instance costs no compute)
aws ec2 stop-instances --instance-ids <INSTANCE_ID>
aws ec2 start-instances --instance-ids <INSTANCE_ID>   # same address: the Elastic IP stays attached
```

## 8. Known gaps and next steps

- **Origin allowlist, not authentication.** `ALLOWED_ORIGINS` is enforced for the REST endpoints
  (`CORSMiddleware`) and for the WebSocket handshake (checked in `ws_infer()`, which `CORSMiddleware` does not
  cover). Clients that send no `Origin` header at all, such as `backend/scripts/stream_video.py` or a mobile app,
  are allowed; only a browser origin that isn't on the list is refused. There is no authentication or rate
  limiting yet.
- **No CI/CD.** Deployment is a manual `scp` + `docker build`. If it changes often, add a pipeline (e.g. GitHub
  Actions: run the tests, build and push the image to ECR, deploy over SSH).
- **Single instance, no autoscaling or failover.** If the instance goes down, so does the service. Acceptable for
  a demo; for real traffic consider ECS Fargate behind an ALB (see "Option B" in `backend/README.md`).
- **No monitoring or alerting.** Logs are only visible over SSH. Add the CloudWatch agent, or at least an external
  uptime check (e.g. UptimeRobot's free tier), to find out when the service is down.
- **Model accuracy in real use.** 90.1% is the cross-validation mean on clips trimmed to one sign. Live accuracy,
  which also depends on the gesture segmentation in `backend/app/gesture.py`, can be lower.
