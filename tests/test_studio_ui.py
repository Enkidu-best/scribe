"""Model-free Tk smoke: python3 tests/test_studio_ui.py (requires GUI)."""
import os
import sys
import tempfile
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run():
    with tempfile.TemporaryDirectory(prefix="scribe-ui-") as directory:
        root_dir = Path(directory)
        with patch.dict(os.environ, {"HOME": directory, "SCRIBE_HEAVY_LOCK": str(root_dir / "lock"),
                                    "HF_HUB_OFFLINE": "1", "OLLAMA_HOST": "127.0.0.1:9"}):
            from whisper_gui import App, RootTk, ctk
            import whisper_gui as gui
            import theme
            from studio_tk import TYPE_SIZE, palette

            with wave.open(str(root_dir / "test.wav"), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                w.writeframes(b"\0" * 3200)
            theme.apply()
            ctk.set_appearance_mode("Light")
            root = RootTk()
            with (patch.object(App, "_probe_engine"), patch.object(App, "_check_ollama"),
                  patch.object(App, "_prebuild_dict"), patch.object(App, "_probe"),
                  patch.object(gui, "prune_resume")):
                app = App(root, {"theme": "light"})
                for width in (1250, 1440):
                    root.geometry(f"{width}x830")
                    for dark in (False, True):
                        mode = "Dark" if dark else "Light"
                        ctk.set_appearance_mode(mode)
                        root.update()
                        assert app.run_btn.cget("font").cget("size") == TYPE_SIZE["control"]
                        assert app.empty.winfo_viewable()
                        assert app.run_btn.cget("state") == "disabled"
                        assert app.run_btn._apply_appearance_mode(app.run_btn.cget("fg_color")) == palette(dark)["surface"]
                        app._add_paths([str(root_dir / "test.wav")])
                        root.update()
                        assert app.run_btn.winfo_viewable()
                        assert app.run_btn.cget("state") == "normal"
                        assert app.run_btn.cget("text") == "Расшифровать: test.wav"
                        assert app.run_btn._apply_appearance_mode(app.run_btn.cget("fg_color")) == palette(dark)["accent"]
                        assert app.content._apply_appearance_mode(app.content.cget("fg_color")) == palette(dark)["background"]
                        assert app.run_btn.winfo_rootx() + app.run_btn.winfo_width() <= root.winfo_rootx() + root.winfo_width()
                        app.running, app.mode = True, "asr"
                        app._refresh_run_buttons()
                        assert app.all_btn.cget("text") == "Остановить"
                        app.running = False
                        app.clear_files()
                        root.update()
                        assert app.empty.winfo_viewable()
                        print(width, mode, "empty / queued / stop / reset OK")
            root.destroy()


if __name__ == "__main__":
    run()
