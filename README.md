# PCBVision: An Embedded Explainable AI-Based Automated Optical Inspection System for PCB

PCBVision is an integrated Automated Optical Inspection (AOI) prototype for Printed Circuit Boards (PCBs). It combines embedded image acquisition, YOLO-based component and defect detection, OCR, reference-based component verification, explainable AI (XAI), hardware feedback and a web dashboard.

![PCBVision prototype](Images/Collage%20image.png)

---

## Working Demonstration

Watch PCBVision's working prototype in action.

[<img src="PCBVision%20Working%20Prototype%20Video/YT%20Thumbnail.jpeg" width="450" alt="PCBVision Working Prototype">](https://www.youtube.com/watch?v=T1Ay02r9eoU)

[Watch the Complete Demonstration on YouTube](https://www.youtube.com/watch?v=T1Ay02r9eoU)

---

## Project repositories

| Module                                         | Repository                                                                                      |
| ---------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Raspberry Pi firmware and hardware integration | [PCBVision — Jalmesh53](https://github.com/Jalmesh53/PCBVision) (this repository)               |
| Machine learning, training and evaluation      | [PCBVision-ML-Module — SiddheshMurkute](https://github.com/SiddheshMurkute/PCBVision-ML-Module) |
| Windows backend and web dashboard              | [PCB-Vision — prit-esh-20](https://github.com/prit-esh-20/PCB-Vision)                           |

The trained inference weights are included in this repository. The training notebooks and dashboard source are maintained separately.

## System architecture

```mermaid
flowchart TD
    A[Camera or uploaded image] --> B[YOLO detection]
    B --> C[Component OCR]
    C --> D[X-MCCV verification]
    T[Reference template] --> D
    D --> E[Decision engine]
    E --> F[XAI artifacts and optional OpenRouter explanation]
    E --> G[LEDs, buzzer and LCD]
    F --> H[Raspberry Pi FastAPI service]
    H <--> I[Windows FastAPI backend]
    I <--> J[PostgreSQL database]
    I <--> K[React dashboard]
```

The Raspberry Pi performs inspection and controls the physical hardware. The Windows backend coordinates requests, stores inspection records and serves the dashboard. Successful inference does not guarantee successful database persistence or frontend rendering.

## Features and inspection workflow

- Camera-based and uploaded-image inspection.
- YOLO object detection with class labels, confidence scores and bounding boxes.
- OCR for visible component markings.
- X-MCCV checks for presence, count, position, identity, orientation, polarity, size/shape and spacing, where applicable.
- Template-based and detection-only inspection modes.
- Component-level and overall inspection decisions.
- Grad-CAM heatmaps, overlays and optional language-model explanations.
- Physical status feedback through LEDs, buzzer and LCD.
- Dashboard inspection history, analytics and reporting.

The inspection pipeline acquires an image, detects components, extracts applicable OCR and measurement information, performs verification, determines the inspection status and generates explainability artifacts. The API returns inspection information to the Windows backend for persistence and presentation.

### Inspection modes and decisions

Template-based inspection compares detected components with expected reference information. Detection-only inspection evaluates available evidence without a selected reference template. Checks requiring unavailable reference values cannot establish a meaningful comparison.

| Status       | Meaning                                                                   |
| ------------ | ------------------------------------------------------------------------- |
| `PASS`       | Applicable evidence satisfies the configured decision rules.              |
| `FAIL`       | An applicable check fails or a recognized defect triggers a failure rule. |
| `UNVERIFIED` | Available evidence is insufficient for a definitive verification result.  |

A detection-only PASS is not proof that a PCB is defect-free. Optical inspection does not replace electrical testing.

## Machine learning module

The companion ML repository documents a YOLO11s model trained for 100 epochs at 640 × 640 input resolution, using a dataset of 8,820 images and 89 classes. The documented defect classes are missing pad, mouse bite, open circuit, short circuit, spur and spurious copper.

### Reported test-set performance

| Metric                   |  Value |
| ------------------------ | -----: |
| Precision                | 89.46% |
| Recall                   | 78.96% |
| mAP@50                   | 85.75% |
| mAP@50–95                | 66.21% |
| Test images              |    882 |
| Ground-truth annotations |  9,345 |

Source: [ML evaluation summary](https://github.com/SiddheshMurkute/PCBVision-ML-Module/blob/main/runs/detect/yolo11s_89class_v1/evaluation/FINAL_EVALUATION_SUMMARY.json).

These metrics describe the evaluated detection model, not complete PCB inspection accuracy or Raspberry Pi inference speed. Binary equivalence between the evaluated checkpoint and the deployed `best.pt` has not been independently established. The original training dataset is not included in the ML repository.

## Hardware configuration

The firmware targets the Raspberry Pi inspection system with a compatible autofocus camera, status LEDs, buzzer and I2C LCD. The following settings are taken from `firmwares/hardware/hardware.py`.

| Peripheral | BCM GPIO / configuration        | Pi physical pin |
| ---------- | ------------------------------- | --------------- |
| Green LED  | GPIO 17                         | 11              |
| Red LED    | GPIO 27                         | 13              |
| Buzzer     | GPIO 22                         | 15              |
| LCD SDA    | I2C bus 1 / GPIO 2              | 3               |
| LCD SCL    | I2C bus 1 / GPIO 3              | 5               |
| LCD        | 16 × 2, PCF8574, address `0x27` | —               |

The hardware controller displays inspection progress, activates the green LED for PASS, and activates the red LED and buzzer for FAIL or error. Use suitable LED current-limiting resistors and a compatible buzzer driver. Verify LCD supply voltage and I2C logic levels before connecting; Raspberry Pi GPIO is not 5 V tolerant. This table describes software pin assignments, not a verified electrical schematic.

The standalone camera module uses `rpicam-still`, continuous autofocus, ROI `0.15,0.15,0.70,0.70`, and a 180° post-capture rotation. API capture routes have their own capture settings. The inspection configuration defines normalized X/Y bounds of 0.10–0.90.

![Prototype design](Images/design.jpeg)

## Repository structure

```text
PCBVision/
├── firmwares/
│   ├── api/server.py
│   ├── camera/camera.py
│   ├── config/config.py
│   ├── decision/decision.py
│   ├── detection/detector.py
│   ├── hardware/hardware.py
│   ├── ocr/ocr.py
│   ├── verification/x_mccv.py
│   ├── xai/
│   │   ├── xai.py
│   │   └── openrouter_explainer.py
│   ├── templates/
│   ├── models/best.pt
│   ├── data/input/
│   ├── tests/test_detector_xmccv.py
│   ├── main.py
│   ├── server.py
│   ├── requirements.txt
│   └── system_requirements.txt
├── Images/
├── PCBVision Working Prototype Video/
├── .gitignore
├── .gitattributes
└── README.md
```

`main.py` coordinates the inspection pipeline. `api/server.py` provides the API with template capture sessions. `server.py` is the retained alternative API implementation. Generated inputs, outputs, captures, template sessions and XAI results are excluded from version control, except the two retained test inputs.

### Reference templates

The repository preserves `ESP32 Programmer`, `ESP32Cam`, `Test Template 1` and `api_test_board`. Each includes a `template.json` and four reference images. Template creation and selection are implemented in the firmware's `templates/` modules. Select a template explicitly when reference-based inspection is intended; the generated active-template selection file is not distributed.

## Raspberry Pi installation

The existing firmware contains absolute paths pointing to `/home/pi4/PCBVISION`. To preserve the original implementation, deploy the **contents of `firmwares/`** at that exact location, not the entire repository. These instructions assume a Raspberry Pi OS user named `pi4` and a compatible OS release providing `rpicam-apps`.

```bash
sudo apt update
sudo apt install -y git
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Jalmesh53/PCBVision.git ~/PCBVision-source
mkdir -p /home/pi4/PCBVISION
cp -a ~/PCBVision-source/firmwares/. /home/pi4/PCBVISION/
cd /home/pi4/PCBVISION
```

Skipping LFS media downloads avoids downloading the prototype video when deploying only firmware. Install system dependencies from the supplied list:

```bash
grep -Ev '^[[:space:]]*(#|$)' system_requirements.txt | xargs sudo apt install -y
python3 -m venv --system-site-packages venv
source venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/input data/output data/template_sessions captures results
```

The package lists are unpinned. Exact compatibility depends on the OS, architecture, Python version and available PyTorch wheels. The original environment has not yet been reproduced from a fresh installation.

### Configure hardware

Enable I2C through `sudo raspi-config` and reboot if required. Verify the camera, LCD bus, OCR and model file:

```bash
rpicam-hello --list-cameras
i2cdetect -y 1
tesseract --version
ls -lh models/best.pt
```

Check that the LCD address matches `0x27` and the camera is detected before starting the service. The camera status API alone is not a substitute for a successful physical capture.

### Optional OpenRouter configuration

```bash
export OPENROUTER_API_KEY='YOUR_API_KEY'
export OPENROUTER_MODEL='openai/gpt-4o-mini'
```

Set these in the service environment if language-model explanations are required. Do not commit API keys. The external explanation stage requires network access and a valid service configuration.

### Start the Raspberry Pi API

From `/home/pi4/PCBVISION`, with the virtual environment active:

```bash
python -m uvicorn api.server:app --host 0.0.0.0 --port 8000
```

This is the recommended entry point based on the current dashboard client's template-session routes. Port 8000 is a proposed deployment setting, not a verified historical Pi port. The alternative `server:app` implementation is retained but does not provide the same session interface. Do not run both simultaneously against the same hardware.

Check `http://<PI_IP>:8000/health` and `http://<PI_IP>:8000/docs` from the Windows machine. Keep the inspection service on a trusted network; do not expose it directly to the public internet.

## Windows backend and dashboard installation

Clone the separately maintained dashboard repository:

```powershell
git clone https://github.com/prit-esh-20/PCB-Vision.git
cd PCB-Vision\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `backend/.env` with the actual PostgreSQL/Supabase connection and Pi address:

```dotenv
DATABASE_URL=your_actual_postgresql_connection_string
RPI_BASE_URL=http://<PI_IP>:8000
```

Provision a compatible database schema using the companion repository's models and database setup instructions before running inspections. The original database, credentials and historical records are not included in this firmware repository. A complete database bootstrap procedure has not been verified.

Start the backend:

```powershell
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

On Windows, open a second terminal in `PCB-Vision\frontend`. Install a Node.js version compatible with the repository's Vite version, then run:

```powershell
npm ci
```

Create `frontend/.env`:

```dotenv
VITE_API_BASE_URL=http://localhost:8000/api
VITE_USE_MOCK_API=false
```

```powershell
npm run dev
```

Open the URL printed by Vite (normally `http://localhost:5173`). Disabling mock mode is essential for live backend integration. If accessing the dashboard from another device, configure the Windows backend address and CORS settings accordingly.

![Dashboard](Images/dashboard%20%281%29.jpeg)
![Inspection interface](Images/dashboard%20%282%29.jpeg)

## API integration

The following routes are provided by `firmwares/api/server.py`:

| Method | Endpoint             | Purpose                                  |
| ------ | -------------------- | ---------------------------------------- |
| GET    | `/health`            | Service health                           |
| GET    | `/camera/status`     | Camera status                            |
| POST   | `/camera/capture`    | Capture image                            |
| POST   | `/inspection/run`    | Camera inspection                        |
| POST   | `/inspection/upload` | Uploaded-image inspection                |
| GET    | `/inspection/image`  | Retrieve inspection artifact             |
| GET    | `/templates`         | List templates                           |
| POST   | `/templates/start`   | Start reference capture session          |
| POST   | `/templates/next`    | Capture next reference image             |
| POST   | `/templates/finish`  | Finish template session                  |
| POST   | `/templates/cancel`  | Cancel template session                  |
| POST   | `/templates/create`  | Create template from uploaded references |

Use the running FastAPI `/docs` page for request schemas. The Windows backend exposes `/api/inspection/run`, `/api/inspection/upload`, `/api/rpi/health`, `/api/health/database` and other dashboard routes. The backend translates inspection responses and persists records. Raspberry Pi filesystem paths are not directly accessible on Windows; use the image-serving API.

## Explainable AI

The XAI module produces Grad-CAM heatmaps (`heatmap.jpg`) and overlays (`xai_overlay.jpg`) where available. Optional OpenRouter analysis produces structured defect, location, explanation and recommendation fields. These are explanatory outputs, not independent proof of a defect or a replacement for validated inspection criteria. An unavailable explanation must be distinguished from an inspection failure.

## Testing and troubleshooting

From the Pi firmware directory, with the environment active, run individual smoke tests as appropriate:

```bash
python hardware/hardware.py
python camera/camera.py
python detection/detector.py
python tests/test_detector_xmccv.py
python xai/xai.py
```

The retained images are `data/input/test.jpg` and `data/input/pcb_20261004_154241.jpg`. The detector/OCR/X-MCCV integration script constructs a temporary reference from detections; it checks module communication, not independent verification accuracy. Hardware tests activate connected peripherals. These commands have not been rerun on a fresh installation.

For end-to-end testing, verify Pi health, camera capture, Windows database health, dashboard real-API mode, uploaded-image inspection, template inspection, artifact rendering and inspection-history persistence.

| Problem                      | Check                                                    |
| ---------------------------- | -------------------------------------------------------- |
| Model not found              | Exact deployment path and `models/best.pt`               |
| Camera unavailable           | Camera connection, camera listing and capture command    |
| LCD unavailable              | I2C enabled, address, wiring and permissions             |
| Dashboard shows mock results | `VITE_USE_MOCK_API=false`; restart Vite                  |
| Pi result not shown          | Backend logs, network request and response schema        |
| Images missing               | Image-serving API and returned artifact paths            |
| Database failure             | Connection string, schema and transaction errors         |
| Missing XAI explanation      | Artifact generation, API key and external service status |
| UNVERIFIED result            | Available checks, selected template and decision reason  |

## Working prototype

[Watch the working prototype video](PCBVision%20Working%20Prototype%20Video/PCBVision%20Working%20Prototype%20Video.mov).

The `.mov` file is managed by Git LFS. To retrieve it locally, install Git LFS and run `git lfs pull` from the repository root.

## Limitations and reproducibility

- Detection performance depends on training coverage, lighting, focus, component size and camera geometry.
- Reference verification depends on template quality and applicable measurement tolerances.
- Optical inspection cannot establish electrical functionality or detect every possible PCB defect.
- The original Raspberry Pi OS release, exact Python package versions, deployed startup configuration and database bootstrap procedure remain to be recorded.
- The training dataset and original database records are not distributed here.
- Companion repositories evolve independently; their current revisions have not been validated together on a fresh deployment.

The source-based setup guide preserves the existing firmware rather than introducing untested path changes. Full reproducibility requires recording the original environment and validating a clean installation when the hardware is available.

## Acknowledgements and licensing

PCBVision combines the firmware and hardware integration, ML development, and dashboard development maintained in the three linked repositories. Refer to each repository for its respective source and attribution. Public repository visibility does not itself grant an open-source license; confirm applicable licensing and redistribution terms with the respective owners.
