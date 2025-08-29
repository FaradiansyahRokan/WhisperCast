import customtkinter as ctk
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import queue
import threading
import json
import requests
import time
import librosa 


MODEL_WHISPER = "medium"
DEVICE_AUDIO = 12
SAMPLE_RATE = 48000
TARGET_SAMPLE_RATE = 16000 
CHUNK_SECONDS = 10
BLOCK_SIZE = int(SAMPLE_RATE * CHUNK_SECONDS)


audio_queue = queue.Queue()
transcription_queue = queue.Queue()
running = True


def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    audio_queue.put(indata.copy())


def transcribe_thread():
    print("Memuat model Whisper...")
    model = WhisperModel(MODEL_WHISPER, device="cuda", compute_type="float16")
    print("Model Whisper siap.")
    
    while running:
        try:
            audio_data = audio_queue.get(timeout=1)
            audio_np_raw = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            audio_np = librosa.resample(y=audio_np_raw, orig_sr=SAMPLE_RATE, target_sr=TARGET_SAMPLE_RATE)

            segments, info = model.transcribe(audio_np, beam_size=5 , language="id", vad_filter=True)
            text = "".join(segment.text for segment in segments).strip()

            if text:
                transcription_queue.put(text)

        except queue.Empty:
            continue
        except Exception as e:
            print(f"Error di thread transkripsi: {e}")
            break

def ollama_thread(app_ui):
    full_transcript = []
    last_request_time = 0
    
    while running:
        try:
            new_text = transcription_queue.get(timeout=1)
            full_transcript.append(new_text)
            app_ui.update_transcript(f"{new_text} ")

            current_time = time.time()
            if current_time - last_request_time > 15:
                last_request_time = current_time

                context = " ".join(full_transcript)
                
                prompt_summary = f"Berdasarkan transkrip teks berikut, berikan ringkasan Jelas mengenai poin kunci terakhir yang dibahas, beserta berikan poin-poin nya jika ada:\n\n---\n{context}\n---"
                summary = ask_ollama(prompt_summary)
                app_ui.update_summary(summary)

                prompt_suggestion = f"Berdasarkan transkrip teks berikut, sarankan pertanyaan lanjutan yang relevan untuk diajukan. Jawab dengan singkat:\n\n---\n{context}\n---"
                suggestion = ask_ollama(prompt_suggestion)
                app_ui.update_suggestion(suggestion)

        except queue.Empty:
            continue
        except Exception as e:
            print(f"Error di thread Ollama: {e}")
            break

def ask_ollama(prompt):
    try:
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": "llama3.1:8b",
            "prompt": prompt,
            "stream": False
        }
        response = requests.post(url, json=payload)
        response_json = response.json()
        return response_json.get("response", "No response from model.").strip()
    except requests.exceptions.RequestException as e:
        return f"Error connecting to Ollama: {e}"
    
class CoPilotApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Meeting Co-Pilot")
        self.geometry("800x600")
        ctk.set_appearance_mode("dark")

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.grid(row=0, column=0, rowspan=4, padx=10, pady=10, sticky="nsew")
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(1, weight=4) 
        self.main_frame.grid_rowconfigure(3, weight=1)
        self.main_frame.grid_rowconfigure(5, weight=1)

        self.label_transcript = ctk.CTkLabel(self.main_frame, text="🔴 Live Transcript", font=("Arial", 16, "bold"))
        self.label_transcript.grid(row=0, column=0, padx=10, pady=5, sticky="w")
        self.textbox_transcript = ctk.CTkTextbox(self.main_frame, wrap="word")
        self.textbox_transcript.grid(row=1, column=0, padx=10, pady=5, sticky="nsew")

        self.label_summary = ctk.CTkLabel(self.main_frame, text="💡 Key Point Summary", font=("Arial", 16, "bold"))
        self.label_summary.grid(row=2, column=0, padx=10, pady=5, sticky="w")
        self.textbox_summary = ctk.CTkTextbox(self.main_frame, height=50, wrap="word")
        self.textbox_summary.grid(row=3, column=0, padx=10, pady=5, sticky="nsew")

        self.label_suggestion = ctk.CTkLabel(self.main_frame, text="❓ Suggested Question", font=("Arial", 16, "bold"))
        self.label_suggestion.grid(row=4, column=0, padx=10, pady=5, sticky="w")
        self.textbox_suggestion = ctk.CTkTextbox(self.main_frame, height=50, wrap="word")
        self.textbox_suggestion.grid(row=5, column=0, padx=10, pady=5, sticky="nsew")

    def update_transcript(self, text):
        self.textbox_transcript.insert("end", text)
        self.textbox_transcript.see("end")

    def update_summary(self, text):
        self.textbox_summary.delete("1.0", "end")
        self.textbox_summary.insert("1.0", text)

    def update_suggestion(self, text):
        self.textbox_suggestion.delete("1.0", "end")
        self.textbox_suggestion.insert("1.0", text)

def main():
    global running
    
    app = CoPilotApp()
    threading.Thread(target=transcribe_thread, daemon=True).start()
    threading.Thread(target=ollama_thread, args=(app,), daemon=True).start()
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, 
                             blocksize=BLOCK_SIZE, 
                             device=DEVICE_AUDIO, 
                             channels=1, 
                             dtype='int16', 
                             callback=audio_callback):
            print("Aplikasi Co-Pilot berjalan. Mulai berbicara...")
            app.mainloop()

    except Exception as e:
        print(f"Error saat memulai audio stream: {e}")
    finally:
        running = False
        print("Aplikasi berhenti.")

if __name__ == "__main__":
    main()