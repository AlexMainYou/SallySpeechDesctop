# SallySpeechDesctop

Sally Speech V8 is a floating Windows dictation panel for Russian speech. Press right `Ctrl` to start recording, then press it again to transcribe. The app types the result into the active text field.

## Screenshots

**Compact panel · drag the status area to move it**

![The compact Sally Speech panel with separate menu and recording buttons](docs/screenshots/sv8-compact.png)

**Expanded panel · file transcription, copy and save**

![The expanded Sally Speech panel showing sample Russian text and a dark scrollbar](docs/screenshots/sv8-transcript.png)

## Run V8 from source

1. Install Git, Python 3.12 and the [.NET 9 SDK for Windows](https://dotnet.microsoft.com/en-us/download/dotnet/9.0). Make sure `git`, `python` and `dotnet` are on `PATH`. The current WPF project targets .NET 9, which has reached end of support.
2. On a PC with an NVIDIA GPU, install the CUDA builds of PyTorch and TorchAudio for Windows. [PyTorch installation selector](https://pytorch.org/get-started/locally/)
3. Clone the repository and install the Python dependencies:

   ```powershell
   git clone https://github.com/AlexMainYou/SallySpeechDesctop.git
   Set-Location SallySpeechDesctop
   python -m pip install -r requirements.txt
   python -c "import torch; print(torch.cuda.is_available())"
   .\SV8.bat
   ```

The CUDA check should print `True`. The launcher builds the WPF app on first run. V8 uses local GigaAM v3 on CUDA and requires no API key. It downloads the model on first transcription and caches it in `%LOCALAPPDATA%\SallySpeech\model_cache\gigaam\`.

## Controls

| Action | How |
| --- | --- |
| Start or stop recording | Right `Ctrl` or the record button. The three bars show the microphone level. |
| Move the panel | Drag the status text area. The position is restored on the next launch. |
| Open transcription tools | Click the chevron. Each successful dictation replaces the displayed text. |
| Transcribe a file | Open or drag in an audio or video file. For this feature, put `ffmpeg.exe` on `PATH` or next to `SV8.bat`. |
| Keep the transcript | Use the copy button or save it as a `.txt` file. |
| Exit | Press `End` or click the exit button in the expanded panel. |

V8 types dictation into the target field using Windows Unicode input. If the target does not accept it, the text is still available in the expanded panel.

## Earlier versions

The original PyQt version remains available through `SV5.py`. For Groq Whisper in SV5, create a local `.env` file using [`.env.example`](.env.example). [GitHub Releases](https://github.com/AlexMainYou/SallySpeechDesctop/releases)
