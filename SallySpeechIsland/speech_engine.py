import json
import os
import shutil
import subprocess
import sys

if os.name == "nt":
    _CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    _STARTF_USESHOWWINDOW = getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001)
    _SW_HIDE = 0
    _orig_popen_init = subprocess.Popen.__init__

    def _no_window_popen_init(self, *args, **kwargs):
        kwargs["creationflags"] = (kwargs.get("creationflags") or 0) | _CREATE_NO_WINDOW
        startupinfo = kwargs.get("startupinfo")
        if startupinfo is None:
            startupinfo = subprocess.STARTUPINFO()
            kwargs["startupinfo"] = startupinfo
        try:
            startupinfo.dwFlags |= _STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = _SW_HIDE
        except AttributeError:
            pass
        return _orig_popen_init(self, *args, **kwargs)

    subprocess.Popen.__init__ = _no_window_popen_init

import threading
import time
import uuid
import wave

try:
    import torch
    TORCH_IMPORT_ERROR = None
except (ImportError, OSError) as e:
    torch = None
    TORCH_IMPORT_ERROR = e

import numpy as np
import pyaudio
from pynput import keyboard
RATE = 44100
CHANNELS = 1
CHUNK = 1024
GIGAAM_MODEL = "v3_e2e_rnnt"
GIGAAM_MAX_SEGMENT_SECONDS = 24

def get_app_dir():
    return os.environ.get("SALLY_SPEECH_PROJECT") or os.path.dirname(os.path.abspath(__file__))


def get_gigaam_cache_dir():
    cache_base = os.environ.get("LOCALAPPDATA") or get_app_dir()
    return os.path.join(cache_base, "SallySpeech", "model_cache", "gigaam")



protocol = sys.stdout
sys.stdout = sys.stderr
output_lock = threading.Lock()

def emit(event, value):
    with output_lock:
        print(json.dumps({"event": event, "value": value}, ensure_ascii=True), file=protocol, flush=True)


class Event:
    def __init__(self, name):
        self.name = name

    def emit(self, value):
        emit(self.name, value)


class SpeechEngine:
    update_status = Event("status")
    update_status_error = Event("error")
    update_wave = Event("wave")
    set_transcript = Event("transcript")
    append_transcript = Event("append")
    request_paste = Event("paste")
    file = Event("file")

    def __init__(self):
        self.stream = None
        self.audio_buffer = []
        self.next_level_at = 0.0
        self.audio_lock = threading.Lock()
        self.is_recording = False
        self.processing = False
        self.media_running = False
        self.gigaam_model = None
        self.gigaam_load_lock = threading.Lock()
        self.gigaam_inference_lock = threading.Lock()
        self.p = pyaudio.PyAudio()
        self.hotkey_active = False
        self.listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        self.listener.start()

    def on_press(self, key):
        if key == keyboard.Key.ctrl_r and not self.hotkey_active:
            self.hotkey_active = True
            emit("hotkey", True)
        elif key == keyboard.Key.end:
            emit("exit", True)

    def on_release(self, key):
        if key == keyboard.Key.ctrl_r:
            self.hotkey_active = False

    def capture(self, data, frame_count, timing, flags):
        with self.audio_lock:
            if self.is_recording:
                self.audio_buffer.append(data)
        now = time.monotonic()
        if now < self.next_level_at:
            return (None, pyaudio.paContinue)
        self.next_level_at = now + 0.05
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
        if samples.size:
            rms = np.sqrt(np.mean(samples * samples))
            level = (max(0.0, float(rms) - 35.0) / 900.0) ** 0.65
            self.update_wave.emit(min(1.0, level))
        return (None, pyaudio.paContinue)

    def toggle_recording(self):
        if self.processing:
            return
        if self.is_recording:
            with self.audio_lock:
                self.is_recording = False
                audio = b"".join(self.audio_buffer)
                self.audio_buffer.clear()
            self.stream.close()
            self.stream = None
            emit("recording", False)
            if audio:
                self.processing = True
                emit("processing", True)
                self.update_status.emit("Распознаю…")
                threading.Thread(target=self.finish_recording, args=(audio,), daemon=True).start()
            else:
                self.update_status.emit("Запись пуста")
            return

        try:
            self.stream = self.p.open(
                format=pyaudio.paInt16, channels=CHANNELS, rate=RATE, input=True,
                frames_per_buffer=CHUNK, stream_callback=self.capture, start=False,
            )
            self.is_recording = True
            self.stream.start_stream()
        except Exception as error:
            self.is_recording = False
            if self.stream:
                self.stream.close()
                self.stream = None
            self.update_status_error.emit(f"Микрофон недоступен: {error}")
            return
        emit("recording", True)
        self.update_status.emit("Слушаю…")

    def finish_recording(self, audio):
        try:
            self.transcribe_final(audio)
        finally:
            self.processing = False
            emit("processing", False)

    def write_wav(self, audio_data):
        folder = os.path.join(get_app_dir(), "temp_audio")
        os.makedirs(folder, exist_ok=True)
        filename = os.path.join(folder, f"sv7_{uuid.uuid4()}.wav")
        with wave.open(filename, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(self.p.get_sample_size(pyaudio.paInt16))
            wf.setframerate(RATE)
            wf.writeframes(audio_data)
        return filename

    def require_cuda(self):
        if torch is None:
            raise RuntimeError(f"CUDA PyTorch недоступен: {TORCH_IMPORT_ERROR}")
        if not torch.cuda.is_available():
            raise RuntimeError("GigaAM отключён: CUDA недоступна. Режим CPU не используется.")
        return torch.cuda.get_device_name(torch.cuda.current_device())

    def get_gigaam_model(self):
        with self.gigaam_load_lock:
            if self.gigaam_model is None:
                device = self.require_cuda()
                self.update_status.emit(f"Загружаю GigaAM на {device}…")
                import gigaam
                self.gigaam_model = gigaam.load_model(
                    GIGAAM_MODEL, device="cuda", fp16_encoder=True, download_root=get_gigaam_cache_dir()
                )
                if next(self.gigaam_model.parameters()).device.type != "cuda":
                    self.gigaam_model = None
                    raise RuntimeError("GigaAM не загрузился на GPU")
            return self.gigaam_model

    def transcribe_gigaam_file(self, model, wav_file, task_name="Распознаю запись"):
        with wave.open(wav_file, "rb") as source:
            max_frames = source.getframerate() * GIGAAM_MAX_SEGMENT_SECONDS
            if source.getnframes() <= max_frames:
                self.update_status.emit(task_name + "…")
                return (model.transcribe(wav_file).text or "").strip()
            params = source.getparams()
            total_parts = (source.getnframes() + max_frames - 1) // max_frames
            texts = []
            part_number = 0
            while True:
                frames = source.readframes(max_frames)
                if not frames:
                    break
                part_number += 1
                self.update_status.emit(f"{task_name}: фрагмент {part_number}/{total_parts}")
                part = os.path.join(os.path.dirname(wav_file), f"sv7_part_{uuid.uuid4()}.wav")
                try:
                    with wave.open(part, "wb") as target:
                        target.setparams(params)
                        target.writeframes(frames)
                    text = (model.transcribe(part).text or "").strip()
                    if text:
                        texts.append(text)
                finally:
                    if os.path.exists(part):
                        os.remove(part)
            return " ".join(texts)

    def transcribe_final(self, audio_data):
        wav_file = None
        try:
            wav_file = self.write_wav(audio_data)
            with self.gigaam_inference_lock:
                text = self.transcribe_gigaam_file(self.get_gigaam_model(), wav_file)
            if text:
                self.append_transcript.emit(text)
                self.request_paste.emit(text + " ")
                self.update_status.emit("Готово")
            else:
                self.update_status.emit("Тишина — текста нет")
        except Exception as e:
            self.update_status_error.emit(f"Ошибка распознавания: {e}")
        finally:
            if wav_file and os.path.exists(wav_file):
                try:
                    os.remove(wav_file)
                except OSError:
                    pass

    def find_ffmpeg(self):
        bundled = os.path.join(get_app_dir(), "ffmpeg.exe")
        return bundled if os.path.isfile(bundled) else shutil.which("ffmpeg")

    def convert_media_to_wav(self, source):
        ffmpeg = self.find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("FFmpeg не найден. Добавьте ffmpeg.exe в PATH или рядом с программой.")
        folder = os.path.join(get_app_dir(), "temp_audio")
        os.makedirs(folder, exist_ok=True)
        output = os.path.join(folder, f"sv7_media_{uuid.uuid4()}.wav")
        result = subprocess.run(
            [ffmpeg, "-y", "-i", source, "-vn", "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", output],
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0 or not os.path.exists(output):
            if os.path.exists(output):
                os.remove(output)
            details = result.stderr.decode(errors="replace").strip().splitlines()
            raise RuntimeError(details[-1] if details else "FFmpeg не смог прочитать этот файл")
        return output

    def start_media_transcription(self, source):
        if self.media_running:
            self.update_status.emit("Предыдущий файл ещё распознаётся")
            return
        if not os.path.isfile(source):
            self.update_status_error.emit("Файл не найден")
            return
        self.media_running = True
        self.file.emit(os.path.basename(source))

        self.set_transcript.emit("")
        threading.Thread(target=self.transcribe_media, args=(source,), daemon=True).start()

    def transcribe_media(self, source):
        wav_file = None
        try:
            self.update_status.emit("Подготавливаю аудио через FFmpeg…")
            wav_file = self.convert_media_to_wav(source)
            self.update_status.emit("Загружаю GigaAM GPU…")
            with self.gigaam_inference_lock:
                text = self.transcribe_gigaam_file(self.get_gigaam_model(), wav_file, "Распознаю файл")
            self.set_transcript.emit(text or "В файле не удалось найти речь.")
            self.update_status.emit("Файл распознан")
        except Exception as e:
            self.set_transcript.emit(f"Ошибка: {e}")
            self.update_status_error.emit("Не удалось распознать файл")
        finally:
            if wav_file and os.path.exists(wav_file):
                try:
                    os.remove(wav_file)
                except OSError:
                    pass
            self.media_running = False
            self.file.emit("")

if __name__ == "__main__":
    engine = SpeechEngine()
    emit("ready", True)
    try:
        for line in sys.stdin:
            try:
                message = json.loads(line)
                if message["action"] == "record":
                    engine.toggle_recording()
                elif message["action"] == "file":
                    engine.start_media_transcription(message["value"])
            except Exception as error:
                engine.update_status_error.emit(str(error))
    finally:
        engine.listener.stop()
        if engine.stream:
            engine.stream.close()
        engine.p.terminate()
