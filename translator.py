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
    """VAD（無音検知）を用いたストリーミング録音ループ"""
    print("ストリーム録音開始... (話し声に反応して自動で区切ります)")
    print("停止するには Ctrl+C")

    buffer = []            # 音声データを一時的に溜めるリスト
    is_recording = False   # 現在録音中（発話中）かどうかのフラグ
    silence_frames = 0     # 無音が続いているフレーム数
    limit_frames = int(SAMPLE_RATE * SILENCE_LIMIT) # 無音判定の限界フレーム数

    def audio_callback(indata, frames, time_info, status):
        """マイクから音声データが入ってくるたびに呼ばれる関数"""
        nonlocal is_recording, silence_frames, buffer
        
        if status:
            print(f"ステータスエラー: {status}")

        # 1. 現在の音量（RMS: 二乗平均平方根）を計算
        volume = np.sqrt(np.mean(indata**2))

        # 2. 音量が閾値を超えたら録音（発話）開始
        if volume > THRESHOLD:
            if not is_recording:
                print("\n🗣️ 発話を検知しました。録音中...")
                is_recording = True
            silence_frames = 0 # 音が鳴っているので無音カウンターをリセット
        
        # 3. 録音中の場合の処理
        if is_recording:
            # データをバッファに追加 (copy()しないと上書きされてしまうため注意)
            buffer.append(indata.copy())
            
            # 音量が閾値以下の場合は無音カウンターを増やす
            if volume <= THRESHOLD:
                silence_frames += frames
                
            # 4. 無音が一定時間（SILENCE_LIMIT）続いたら録音終了・キューへ送信
            if silence_frames > limit_frames:
                # バッファに溜まった細かい配列を1つの音声配列に結合
                audio_data = np.concatenate(buffer, axis=0)
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                
                # キューに送信して別スレッドのWhisperに処理させる
                audio_queue.put((audio_data, timestamp))
                
                # 次の発話に向けてリセット
                buffer = []
                is_recording = False
                silence_frames = 0
                print("録音完了 -> 翻訳キューへ送信しました。待機中...")

    try:
        # InputStreamを開いてマイクを常時監視
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, callback=audio_callback):
            while True:
                time.sleep(0.1) # メインスレッドはブロックせずに待機し続ける

    except KeyboardInterrupt:
        print("\n録音停止。")

if __name__ == "__main__":
    threading.Thread(target=process_audio, daemon=True).start()
    record_audio()