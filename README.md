# YouTube Song Segmenter

Automatically detect and timestamp individual songs in YouTube videos using OpenAI's Whisper and GPT-4.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![OpenAI](https://img.shields.io/badge/OpenAI-Whisper%20%26%20GPT--4-412991.svg)](https://openai.com/)

## Features

- 🎵 **Automatic Song Detection**: Uses AI to identify individual songs in music compilations, DJ sets, and playlists
- 🎤 **Advanced Transcription**: Leverages OpenAI Whisper for accurate audio transcription with word-level timestamps
- 🤖 **Intelligent Analysis**: Uses GPT-4 to analyze content and identify song boundaries
- 🎯 **Audio Feature Analysis**: Combines AI with audio processing to detect rhythm, tempo, and spectral changes
- 📊 **Multiple Export Formats**: Outputs timestamps in text, JSON, and YouTube chapters format
- ⚡ **Easy to Use**: Simple command-line interface

## Installation

1. **Clone the repository**:
```bash
git clone https://github.com/yourusername/youtube_song_segmenter.git
cd youtube_song_segmenter
```

2. **Install Python dependencies**:
```bash
pip install -r requirements.txt
```

3. **Install FFmpeg** (required for audio processing):
   - **macOS**: `brew install ffmpeg`
   - **Ubuntu/Debian**: `sudo apt install ffmpeg`
   - **Windows**: Download from https://ffmpeg.org/

4. **Set up OpenAI API Key**:
```bash
export OPENAI_API_KEY="your-openai-api-key-here"
```

## Usage

### Basic Usage
```bash
python main.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

### Advanced Options
```bash
# Specify output file
python main.py "https://www.youtube.com/watch?v=VIDEO_ID" --output my_playlist.txt

# Use specific API key
python main.py "https://www.youtube.com/watch?v=VIDEO_ID" --api-key sk-your-key

# Export only JSON format
python main.py "https://www.youtube.com/watch?v=VIDEO_ID" --json-only

# Don't save files, only print to console
python main.py "https://www.youtube.com/watch?v=VIDEO_ID" --no-export
```

## Example Output

```
📺 VIDEO: Epic Music Mix 2024 - Best Gaming Music
⏱️  DURATION: 45m 23s
================================================================

🎵 SONG SEGMENTS:
----------------------------------------
 1. 00:00 - 03:45 [3m 45s]
    🎤 Warrior's Call
    👤 Epic Music World
    📊 Confidence: 85%

 2. 03:45 - 07:20 [3m 35s]
    🎤 Digital Dreams
    👤 Unknown Artist
    📊 Confidence: 72%

 3. 07:20 - 11:10 [3m 50s]
    🎤 Unknown Song 3
    👤 Unknown Artist
    📊 Confidence: 68%
    💭 Detected spectral change and tempo shift
```

## How It Works

1. **Audio Extraction**: Downloads and converts YouTube video to audio using `yt-dlp`
2. **Feature Analysis**: Analyzes audio for tempo, rhythm, spectral changes, and silence patterns
3. **Transcription**: Uses OpenAI Whisper to transcribe audio with precise timestamps
4. **AI Analysis**: GPT-4 analyzes the transcript to identify song titles, artists, and boundaries
5. **Boundary Detection**: Combines AI insights with audio analysis to determine final song segments
6. **Output Generation**: Exports results in multiple formats for easy use

## Output Formats

The tool generates three files:

- **`.txt`**: Human-readable timestamps with song information
- **`.json`**: Machine-readable data with full analysis results
- **`_chapters.txt`**: YouTube chapters format for video descriptions

See the [`examples/`](examples/) directory for sample outputs.

## Requirements

- Python 3.8+
- OpenAI API key with access to Whisper and GPT-4
- FFmpeg installed on your system
- Internet connection for YouTube downloads and OpenAI API

## Limitations

- Works best with music videos that have clear song boundaries
- Accuracy depends on audio quality and content type
- Processing time varies based on video length (typically 2-5x video duration)
- Requires OpenAI API credits

## Troubleshooting

**"No songs detected"**: The video might contain:
- A single continuous track
- Instrumental music without clear boundaries
- Non-music content

**"Network error"**: Check your internet connection and API key

**"FFmpeg not found"**: Install FFmpeg using your system's package manager

## Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [OpenAI](https://openai.com/) for Whisper and GPT-4 APIs
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) for YouTube video downloading
- [librosa](https://librosa.org/) for audio analysis