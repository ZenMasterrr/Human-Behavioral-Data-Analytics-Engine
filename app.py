import os
from flask import Flask, request, jsonify, send_file
from TTS.api import TTS
import speech_recognition as sr
from langdetect import detect
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import numpy as np
import psycopg2
from datetime import datetime
import io
import scipy.io.wavfile as wavfile
import subprocess

app = Flask(__name__)


 
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "true"
os.environ["TORCH_HUB_TRUST_REPO"] = "true"


monitor_process = None

def initialize_models():
   
    try:
        tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", gpu=torch.cuda.is_available())
    except Exception as e:
        print(f"Error initializing TTS: {e}")
        exit(1)

   
    try:
        recorder = sr.Recognizer()
    except Exception as e:
        print(f"Error initializing SpeechRecognition: {e}")
        exit(1)

    
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    try:
        tokenizer = AutoTokenizer.from_pretrained("fine_tuned_qwen")
        model = AutoModelForCausalLM.from_pretrained("fine_tuned_qwen", torch_dtype=torch.float32, device_map=None, trust_remote_code=True)
    except Exception as e:
        print(f"Error initializing Qwen2.5: {e}")
        exit(1)

    return tts, recorder, tokenizer, model


try:
    db_conn = psycopg2.connect(
        dbname="chatbot_db",
        user=os.getenv("PG_USER", "chatbot_user"),
        password=os.getenv("PG_PASSWORD", "my_secure_password_123"),
        host="localhost",
        port="5432"
    )
    cursor = db_conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id SERIAL PRIMARY KEY,
            user_input TEXT,
            bot_response TEXT,
            language VARCHAR(10),
            timestamp TIMESTAMP
        )
    """)
    db_conn.commit()
except Exception as e:
    print(f"Database connection error: {e}")
    exit(1)

def generate_speech(text, language, tts):
    try:
        output_path = f"static/output_{language}_{int(datetime.now().timestamp())}.wav"
        tts.tts_to_file(
            text=text,
            speaker_wav=f"voices/my_voice_{language}.wav",
            language=language,
            file_path=output_path
        )
        return output_path
    except Exception as e:
        print(f"Error generating speech: {e}")
        return None

def get_qwen_response(user_input, tokenizer, model):
    try:
        messages = [{"role": "user", "content": user_input}]
        inputs = tokenizer.apply_chat_template(messages, tokenize=True, return_tensors="pt").to("cuda" if torch.cuda.is_available() else "cpu")
        outputs = model.generate(inputs, max_length=150, num_return_sequences=1)
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response.split("user:")[-1].strip().replace("assistant:", "").strip()
    except Exception as e:
        print(f"Error generating response: {e}")
        return "Sorry, I couldn't process that."

@app.route("/")
def index():
    return send_file("templates/index.html")

@app.route("/chat", methods=["POST"])
def chat():
    global monitor_process
    try:
        user_input = None
        is_audio = False

       
        if request.is_json:
            data = request.json
            user_input = data.get("text")
            is_audio = data.get("is_audio", False)
        
        elif "audio" in request.files:
            audio_file = request.files["audio"]
            audio_data = audio_file.read()
            
            sample_rate, audio_array = wavfile.read(io.BytesIO(audio_data))
            if len(audio_array.shape) > 1:
                audio_array = audio_array[:, 0] 
            audio_array = audio_array.astype(np.float32) / 32768.0  
            
            wav_io = io.BytesIO()
            wavfile.write(wav_io, sample_rate, (audio_array * 32768).astype(np.int16))
            wav_io.seek(0)
            with sr.AudioFile(wav_io) as source:
                audio = recorder.record(source)
                try:
                    user_input = recorder.recognize_google(audio, language="en-IN" if detect(audio_array.tobytes()) != "hi" else "hi-IN")
                except sr.UnknownValueError:
                    return jsonify({"error": "Could not understand audio"}), 400
                except sr.RequestError as e:
                    return jsonify({"error": f"Speech recognition error: {e}"}), 500
            is_audio = True

        if not user_input:
            return jsonify({"error": "No input provided"}), 400

        user_input_lower = user_input.lower()
        language = detect(user_input) if user_input else "en"
        language = "hi" if language.startswith("hi") else "en"

        
        if "youtube" in user_input_lower:
            if "search youtube for" in user_input_lower or "play youtube" in user_input_lower or "find youtube" in user_input_lower:
                search_match = user_input_lower.split("youtube")[-1].strip()
                query = search_match.replace("for", "").strip() if search_match else None
                if query:
                    return jsonify({"response": f"Searching YouTube for {query}", "audio_url": generate_speech(f"Searching YouTube for {query}", language, tts), "redirect": f"https://www.youtube.com/results?search_query={query}"})
                else:
                    return jsonify({"response": "Opening YouTube", "audio_url": generate_speech("Opening YouTube", language, tts), "redirect": "https://www.youtube.com"})
            return jsonify({"response": "Opening YouTube", "audio_url": generate_speech("Opening YouTube", language, tts), "redirect": "https://www.youtube.com"})

        
        if "activate whatsapp" in user_input_lower:
            if monitor_process is None or monitor_process.poll() is not None:
                monitor_process = subprocess.Popen(["python", "monitor_email.py"])
                response = "WhatsApp alerts activated"
                return jsonify({"response": response, "audio_url": generate_speech(response, language, tts)})
            return jsonify({"response": "WhatsApp alerts already running", "audio_url": generate_speech("WhatsApp alerts already running", language, tts)})

        if "deactivate whatsapp" in user_input_lower:
            if monitor_process is not None and monitor_process.poll() is None:
                monitor_process.terminate()
                monitor_process = None
                response = "WhatsApp alerts deactivated"
                return jsonify({"response": response, "audio_url": generate_speech(response, language, tts)})
            return jsonify({"response": "WhatsApp alerts not running", "audio_url": generate_speech("WhatsApp alerts not running", language, tts)})

       
        bot_response = get_qwen_response(user_input, tokenizer, model)
        audio_file = generate_speech(bot_response, language, tts)

        if not audio_file:
            return jsonify({"error": "Failed to generate audio"}), 500

        cursor.execute(
            "INSERT INTO conversations (user_input, bot_response, language, timestamp) VALUES (%s, %s, %s, %s)",
            (user_input, bot_response, language, datetime.now())
        )
        db_conn.commit()

        return jsonify({"response": bot_response, "audio_url": f"/{audio_file}"})
    except Exception as e:
        print(f"Error in /chat: {e}")
        return jsonify({"error": "Internal server error"}), 500

@app.route("/history", methods=["GET"])
def get_history():
    try:
        cursor.execute("SELECT user_input, bot_response, language, timestamp FROM conversations ORDER BY timestamp DESC")
        history = [{"user_input": row[0], "bot_response": row[1], "language": row[2], "timestamp": str(row[3])} for row in cursor.fetchall()]
        return jsonify(history)
    except Exception as e:
        print(f"Error in /history: {e}")
        return jsonify({"error": "Failed to fetch history"}), 500

@app.route("/static/<path:path>")
def serve_static(path):
    return send_file(f"static/{path}")

if __name__ == '__main__':
    tts, recorder, tokenizer, model = initialize_models()
    os.makedirs("static", exist_ok=True)
    os.makedirs("voices", exist_ok=True)
    app.run(debug=True, host="0.0.0.0", threaded=False)