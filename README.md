<a id="top"></a>

<p align="center">
  <img src="docs/assets/banner.webp" alt="INNO Campus Guide Robot: ask where to go, and it listens, answers aloud and sends the robot there" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/MahmoudNagiubX/Intelligent-Campus-Guide-Robot/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/MahmoudNagiubX/Intelligent-Campus-Guide-Robot/ci.yml?branch=main&style=flat-square&label=tests&logo=githubactions&logoColor=white" alt="Test status" /></a>
  <img src="https://img.shields.io/badge/award-1st%20place%20overall%2C%20Made%20in%20ECU-B4501A?style=flat-square" alt="award: 1st place overall, Made in ECU" />
  <img src="https://img.shields.io/badge/languages-English%20%2B%20Arabic-B4501A?style=flat-square" alt="languages: English + Arabic" />
  <img src="https://img.shields.io/badge/runs%20on-Raspberry%20Pi%205-B4501A?style=flat-square&logo=raspberrypi&logoColor=white" alt="runs on: Raspberry Pi 5" />
</p>

<p align="center">
  <a href="#overview"><b>Overview</b></a> &nbsp;•&nbsp; <a href="#features"><b>Features</b></a> &nbsp;•&nbsp; <a href="#how-it-works"><b>How it works</b></a> &nbsp;•&nbsp; <a href="#getting-started"><b>Getting started</b></a> &nbsp;•&nbsp; <a href="#testing"><b>Testing</b></a> &nbsp;•&nbsp; <a href="#limitations"><b>Limitations</b></a>
</p>

## Overview

INNO is a guide robot built for the Egyptian Chinese University (ECU). Ask it where a room, lab, department or staff member is. It answers out loud and can send the robot there.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/animated/guide-dark.svg" />
    <img src="docs/animated/guide-light.svg" alt="A visitor asks INNO where the library is. The robot answers aloud and rolls towards it." width="100%" />
  </picture>
</p>

This repository holds the robot's voice, search and conversation software. Answers about the campus come from the university's own data first, so the robot doesn't have to guess.

<table>
  <tr>
    <td align="center" width="55%">
      <img src="docs/assets/inno-at-ecu.webp" alt="White INNO guide robot beside its project banner on a university balcony" width="100%" /><br />
      <sub><b>On show at ECU</b></sub>
    </td>
    <td align="center" width="45%">
      <img src="docs/assets/inno-in-lab.webp" alt="INNO robot in the lab with its small upper screen switched on" width="100%" /><br />
      <sub><b>In the lab</b></sub>
    </td>
  </tr>
</table>

## Features

| Feature | What it does |
| :--- | :--- |
| **Wake word** | Listens for "Hey INNO" on the robot itself |
| **Campus answers** | Finds buildings, rooms, labs, departments, staff, office hours and landmarks |
| **Two languages** | Understands English, with optional Egyptian Arabic |
| **Clarifying questions** | Asks what you mean when a place name fits more than one location |
| **Natural conversation** | Remembers the last few turns and lets you interrupt |
| **Safe navigation** | Sends the robot only to known destination codes, never to free-form instructions |
| **Live status** | Shares its state with screens through JSON, WebSocket or MQTT |
| **Recovery** | Restarts itself after a failure and falls back when a cloud service is down |

## How it works

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#fdeee4','primaryTextColor':'#1b1f24','primaryBorderColor':'#b4501a','lineColor':'#b4501a','edgeLabelBackground':'#ffffff'}}}%%
flowchart LR
    A[Microphone] --> B[openWakeWord]
    B --> C[Silero VAD]
    C --> D[Streaming STT]
    D --> E[Language Detection and Normalization]
    E --> F[Intent Router]
    F --> G[Hybrid Retrieval]
    G --> H[(SQLite + FTS5)]
    G --> I[ECU Knowledge Cache]
    H --> J[Grounded Response Composer]
    I --> J
    F --> J
    J --> K[Text-to-Speech]
    K --> L[Speaker Playback]
    J --> M[Navigation Bridge]
    M --> N[Robot Motion Controller]
    C --> O[Session State Machine]
    O --> P[JSON / WebSocket / MQTT Status]
```

1. **Wake.** openWakeWord hears "Hey INNO" and Silero VAD finds where speech starts and stops.
2. **Listen.** Deepgram turns English into text. In bilingual mode, ElevenLabs handles Arabic.
3. **Understand.** A router decides whether you asked about the campus, a route, your studies or something else.
4. **Search.** SQLite looks for a match in the campus data. If nothing fits, INNO checks its ECU knowledge, then asks a language model.
5. **Answer.** The reply is spoken with edge-tts, and a confirmed destination goes to the robot's motion controller.

## Built with

<p align="center">
  <img src="https://img.shields.io/badge/Python%203.11-B4501A?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/Raspberry%20Pi%205-B4501A?style=for-the-badge&logo=raspberrypi&logoColor=white" alt="Raspberry Pi 5" />
  <img src="https://img.shields.io/badge/Pipecat-B4501A?style=for-the-badge" alt="Pipecat" />
  <img src="https://img.shields.io/badge/openWakeWord-B4501A?style=for-the-badge" alt="openWakeWord" />
  <img src="https://img.shields.io/badge/Deepgram-B4501A?style=for-the-badge&logo=deepgram&logoColor=white" alt="Deepgram" />
  <img src="https://img.shields.io/badge/ElevenLabs-B4501A?style=for-the-badge&logo=elevenlabs&logoColor=white" alt="ElevenLabs" />
  <img src="https://img.shields.io/badge/Groq-B4501A?style=for-the-badge" alt="Groq" />
  <img src="https://img.shields.io/badge/SQLite%20FTS5-B4501A?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite FTS5" />
  <img src="https://img.shields.io/badge/Docker-B4501A?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
</p>

## Getting started

### Requirements

| What | Details |
| :--- | :--- |
| Python | 3.11 or 3.12 |
| Audio | A microphone and a speaker |
| Internet | Needed for the cloud speech and language services |
| API keys | Deepgram and Groq, plus ElevenLabs for Arabic |

### Installation

**1. Download the project and install its packages**

```bash
git clone https://github.com/MahmoudNagiubX/Intelligent-Campus-Guide-Robot.git
cd Intelligent-Campus-Guide-Robot
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -c constraints.txt
cp .env.example .env
```

**2. Add your keys to `.env`**

```env
DEEPGRAM_API_KEY=your_deepgram_key_here
GROQ_API_KEY=your_groq_key_here
ENGLISH_ONLY_MODE=true
```

**3. Check the setup, then start INNO**

```bash
python -m scripts.health_check
python -m app.main
```

Say "Hey INNO, where is the robotics lab?"

> [!TIP]
> On a Raspberry Pi, follow the [Raspberry Pi setup guide](docs/raspberry_pi_setup.md) instead. The versions in `constraints.txt` haven't been tried there.

<details>
<summary><b>Settings</b></summary>
<br />

| Setting | What it does |
| :--- | :--- |
| `ENGLISH_ONLY_MODE=false` | Turns on Arabic. Also set `ELEVENLABS_API_KEY` |
| `MQTT_ENABLED=true` | Shares the robot's state over MQTT. Also set `MQTT_BROKER`, `MQTT_USERNAME` and `MQTT_PASSWORD` |

</details>

## Testing

| Command | What it runs |
| :--- | :--- |
| `pytest -q -m "not hardware"` | Every test that needs no hardware or keys, the same as CI |
| `pytest tests/unit -q` | Unit tests |
| `pytest tests/integration -q` | Integration tests |
| `python -m scripts.smoke_test` | A quick run with stand-in services |
| `python -m scripts.health_check` | A check of settings, audio devices, models and storage |

`scripts/debug/` has small tools for checking the microphone, wake word and search by hand.

## Project structure

<details>
<summary><b>Show the folders</b></summary>

```text
Intelligent-Campus-Guide-Robot/
├── app/
│   ├── actions/          # Navigation bridge and command bus
│   ├── audio/            # Microphone capture and session management
│   ├── config/           # Typed environment configuration
│   ├── llm/              # Groq client and model contracts
│   ├── pipeline/         # Pipecat runtime and conversation controller
│   ├── retrieval/        # English/Arabic retrieval and ECU knowledge
│   ├── routing/          # Intent classification
│   ├── storage/          # SQLite schema and CSV synchronization
│   ├── stt/              # Deepgram and optional Arabic STT
│   ├── tts/              # Speech synthesis and playback
│   ├── ui/               # Runtime status, WebSocket, and MQTT publishing
│   ├── vad/              # Silero voice activity detection
│   ├── wakeword/         # Local wake-word detection
│   └── main.py           # Runtime entry point
├── data/                 # Bilingual campus data and runtime storage
├── docker/               # Container image definition
├── docs/                 # Raspberry Pi deployment documentation
├── models/               # Local wake-word model
├── prompts/              # Router and response prompts
├── scripts/              # Health checks, smoke tests, and data refresh tools
├── tests/                # Unit, integration, end-to-end, and hardware tests
├── .env.example
├── constraints.txt
├── Makefile
└── requirements.txt
```

</details>

## Limitations

- INNO answers questions about the campus. It isn't a general chatbot.
- Speech and language services need a steady internet connection.
- A separate motion controller moves the robot.
- Microphone and echo settings need tuning for each robot.
- The automated tests don't cover the physical robot, real microphones or live cloud services.
- Answers are only as current as the campus data files.

## Team

INNO was built by **INNOVATRONICS**, a student robotics team at the Egyptian Chinese University. The robot won **1st place overall at the Made in ECU Competition**.

| Person | Part in this repository |
| :--- | :--- |
| [Mahmoud Nagiub](https://github.com/MahmoudNagiubX) | AI and voice system: conversation, campus search, Arabic support and Raspberry Pi setup |
| Muhammad Mohsen | Contributor |

---

<p align="center">
  Built by <a href="https://github.com/MahmoudNagiubX"><b>Mahmoud Nagiub</b></a>, Software Engineering student at the Egyptian Chinese University
  <br />
  <a href="https://github.com/MahmoudNagiubX">GitHub</a> &nbsp;•&nbsp; <a href="https://www.linkedin.com/in/mahmoudnagiubb/">LinkedIn</a> &nbsp;•&nbsp; <a href="#top">Back to top</a>
</p>
