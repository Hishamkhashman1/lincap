# Live Caption Overlay

Small local Linux desktop overlay for live romaji captions from system audio.

## What it does

- Captures audio from a PulseAudio/PipeWire monitor source.
- Transcribes system audio locally with `faster-whisper`.
- Converts the transcript to romaji locally.
- Shows the latest romaji caption lines in a small always-on-top overlay.
- Keeps the implementation local: no cloud, no database, no web app.

## Install dependencies

Install the required system tools first:

```bash
# Ubuntu / Debian
sudo apt install pulseaudio-utils pipewire-audio-client-libraries

# Fedora
sudo dnf install pulseaudio-utils pipewire-utils

# Arch
sudo pacman -S libpulse pipewire-pulse
```

Create a virtual environment if you want, then install:

```bash
pip install -r requirements.txt
```

`faster-whisper` also needs a model download the first time you run it. The default model in this app is `base`, which is a better fit for live captions than `small` on CPU.

## Find the monitor source

On Linux, system audio is usually exposed as a monitor source. That source captures whatever is playing through your speakers or headphones.

List available monitor sources:

```bash
python overlay_translator.py --list-sources
```

Look for a source name containing `.monitor`, for example:

- `alsa_output.pci-0000_00_1f.3.analog-stereo.monitor`

If you are using PipeWire, the device often appears as a monitor for the active sink.

## Run the app

Start the overlay:

```bash
python overlay_translator.py
```

The window is frameless, translucent, always on top, and draggable with the mouse.

## Select an audio source

If the default monitor source is not the one you want, pass either:

- a source id from `--list-sources`
- part of the source name

Examples:

```bash
python overlay_translator.py --source 1646
python overlay_translator.py --source monitor
python overlay_translator.py --source alsa_output.pci-0000_00_1f.3.analog-stereo.monitor
```

## Controls

- `Start` begins capture and captions.
- `Stop` stops capture.
- `Clear` clears the overlay text.
- `Quit` exits the app.

## Notes

- The app only targets PulseAudio/PipeWire monitor sources, not microphone inputs.
- This app reads short audio slices continuously and transcribes a rolling window for live captions.
- The default model is `base` for better responsiveness on CPU. If you want lower latency, try `--model tiny`.
- If you want better quality and can tolerate more delay, try `--model small` or `--model medium`.
