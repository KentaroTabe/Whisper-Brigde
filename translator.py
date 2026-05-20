import os
import queue
import threading
import datetime
import time
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import whisper
import torch
from deep_translator import GoogleTranslator

# ==========================================
# 設定エリア
# ==========================================
# 録音設定
SAMPLE_RATE = 16000
CHANNELS = 1
RECORD_SECONDS = 30

# Whisperモデル設定
# 英語専用モデル "small.en" や "base.en" を使うとさらに精度が上がります
MODEL_SIZE = "small"

# ファイル保存先
AUDIO_DIR = "local_recordings"
TRANSCRIPT_FILE = "english_transcript.txt" # 英語の文字起こし
TRANSLATION_FILE = "japanese_translation.txt" # 日本語への翻訳

# フォルダ作成
os.makedirs(AUDIO_DIR, exist_ok=True)

# キュー作成
audio_queue = queue.Queue()

# --- VAD用の設定 ---
THRESHOLD = 0.02
SILENCE_LIMIT = 1.0

# ==========================================
# 処理関数
# ==========================================

def save_text(filename, text):
    """テキストファイルへの追記保存"""
    with open(filename, "a", encoding="utf-8") as f:
        f.write(text + "\n")

def process_audio():
    """キューから音声を取り出し、ローカルWhisperで文字起こし＆翻訳"""
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"--- モデル読み込み中 ({MODEL_SIZE} / Device: {device}) ---")
    
    try:
        model = whisper.load_model(MODEL_SIZE, device=device)
        print("--- モデル読み込み完了。待機中 ---")
    except Exception as e:
        print(f"モデル読み込みエラー: {e}")
        return

    translator = GoogleTranslator(source='en', target='ja')

    while True:
        audio_data, timestamp = audio_queue.get()
        filename = os.path.join(AUDIO_DIR, f"{timestamp}.wav")
        
        # 音声保存
        wav_data = (audio_data * 32767).astype(np.int16)
        wav.write(filename, SAMPLE_RATE, wav_data)
        print(f"[{timestamp}] 音声保存完了 -> 処理開始")

        try:
            # 言語を英語(en)に指定
            result = model.transcribe(filename, fp16=False, language="en")
            original_text = result["text"].strip()

            if original_text:
                # 英語原文の保存
                log_text = f"[{timestamp}] En: {original_text}"
                print(log_text)
                save_text(TRANSCRIPT_FILE, log_text)

                # 日本語翻訳の保存
                translated_text = translator.translate(original_text)
                log_trans = f"[{timestamp}] Jp: {translated_text}"
                print(log_trans)
                save_text(TRANSLATION_FILE, log_trans)
            else:
                print(f"[{timestamp}] 音声なし判定")

        except Exception as e:
            print(f"処理エラー: {e}")
        
        finally:
            try:
                if os.path.exists(filename): #ファイルが存在するか確認
                    os.remove(filename)
                    print(f"[{timestamp}] 一時ファイルを削除しました")
            except Exception as del_err:
                print(f"ファイル削除エラー: {del_err}")
            audio_queue.task_done()

def record_audio():
    """録音ループ"""
    print(f"録音開始... ({RECORD_SECONDS}秒ごとに分割)")
    print("English Mode: 英語を聞き取って日本語に翻訳します")
    print("停止するには Ctrl+C")

    try:
        while True:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            myrecording = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=CHANNELS)
            sd.wait()
            audio_queue.put((myrecording, timestamp))

    except KeyboardInterrupt:
        print("\n録音停止。")

if __name__ == "__main__":
    threading.Thread(target=process_audio, daemon=True).start()
    record_audio()