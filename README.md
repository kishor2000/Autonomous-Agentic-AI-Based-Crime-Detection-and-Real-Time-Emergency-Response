# Agentic-AI-solution-for-crime-detection-UCF-CRIMES-
Integration of key frame extraction(CLIP) , VLM(Gemma3) , Chatbot(Telegram) and MCP server using  ollama and langchain. 
# Video Analysis MCP Pipeline

A Model Context Protocol (MCP) implementation for video analysis with anomaly detection. This system processes videos through frame extraction, vision-language model (VLM) description, and LLM-based decision making.

## Architecture

The system follows this flow:
1. **Video Input** → Video file is provided
2. **Frame Extraction** → Top K frames are extracted based on anomaly detection scores using CLIP
3. **VLM Processing** → Extracted frames are described using a Vision Language Model (Ollama)
4. **LLM Decision** → Main agent (any Ollama LLM) analyzes descriptions and makes decisions (e.g., which department to notify)

## Components

### Server (`server/`)
- **`frame_extraction.py`**: Frame extraction using CLIP-based anomaly detection
- **`vlm_module.py`**: Vision Language Model integration using Ollama
- **`mcp_server.py`**: MCP server exposing frame extraction and VLM as tools

### Client (`client.py`)
- MCP client that orchestrates the pipeline
- Uses Ollama LLM for decision making based on frame descriptions

## Installation

1. Install dependencies:
```bash
uv sync
# or
pip install -e .
```

2. Make sure you have Ollama installed and running:
```bash
# Install Ollama models you need:
ollama pull llama3.2
ollama pull gemma3:27b  # For VLM (vision model)
```

3. Install CLIP model (will be downloaded automatically on first run)

## Usage

### Running the Client

```bash
python client.py <video_path> [ollama_model]
```

Example:
```bash
python client.py /path/to/video.mp4 llama3.2
```

### Programmatic Usage

```python
import asyncio
from client import VideoAnalysisClient

async def main():
    client = VideoAnalysisClient(
        mcp_server_command=["python", "-m", "server.mcp_server"],
        ollama_model="llama3.2"
    )
    
    result = await client.analyze_video(
        video_path="/path/to/video.mp4",
        k_frames=5
    )
    
    print(result["decision"])

asyncio.run(main())
```

### Running the MCP Server Standalone

The MCP server can be run standalone for use with other MCP clients:

```bash
python -m server.mcp_server
```

## MCP Tools

### `extract_frames`
Extracts top K frames from a video based on anomaly detection scores.

**Parameters:**
- `video_path` (required): Path to input video file
- `k` (optional, default: 5): Number of top frames to extract
- `sample_rate_sec` (optional, default: 0.5): Sampling rate in seconds

**Returns:** JSON with extracted frames (base64 encoded), scores, and timestamps

### `describe_frames`
Generates descriptions for extracted frames using Vision Language Model.

**Parameters:**
- `frames` (required): Array of frame objects from `extract_frames` output
- `prompt` (optional): Custom prompt for VLM

**Returns:** JSON with frame descriptions added

## Configuration

### VLM Model
Edit `server/vlm_module.py` to change the default VLM model:
```python
VLMProcessor(model_name="gemma3:27b")
```

### Anomaly Detection
Edit `server/frame_extraction.py` to modify anomaly detection prompts and thresholds.

## Output Format

The client returns a dictionary with:
- `video_path`: Path to analyzed video
- `frames`: List of frames with descriptions
- `decision`: LLM decision including:
  - `incident_type`: Type of incident detected
  - `department`: Department to notify
  - `priority`: Priority level
  - `actions`: Recommended actions
  - `reasoning`: Reasoning for the decision
- `summary`: Processing summary

## Requirements

- Python >= 3.11
- CUDA-capable GPU (recommended for CLIP)
- Ollama installed and running
- Video file in supported format (mp4, avi, etc.)

## Notes

- First run will download CLIP model (~150MB)
- Frame extraction can be slow for long videos
- VLM processing time depends on model size and number of frames
- Make sure Ollama is running before using the client
