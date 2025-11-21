import whisper
import sounddevice as sd
import numpy as np


def realtime_transcription():
    model = whisper.load_model(
        "base"
    )  # モデルのサイズを選択 (tiny, base, small, medium, large)
    print("モデルロード完了")

    samplerate = 16000  # Whisper推奨サンプリングレート
    blocksize = 2048  # 音声処理のブロックサイズ (調整可能)

    def callback(indata, frames, time, status):
        if status:
            print(status)
        audio = np.frombuffer(indata, dtype=np.float32).flatten()
        try:  # エラーハンドリングを追加 (念のため)
            text = model.transcribe(
                audio, language="ja"
            )  # language="ja" で日本語を指定。 language=None で自動検出も試してみてください
            print(text["text"])
        except Exception as e:
            print(f"文字起こしエラー: {e}")  # エラー内容をログ出力

    print("録音開始... Ctrl+C で終了")
    try:
        with sd.InputStream(
            samplerate=samplerate,
            blocksize=blocksize,
            channels=1,
            dtype="float32",
            callback=callback,
        ):
            while True:
                pass  # 録音を継続
    except KeyboardInterrupt:
        print("\n録音終了")


if __name__ == "__main__":
    realtime_transcription()
