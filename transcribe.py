import os
import time
from faster_whisper import WhisperModel

# Configuration
INPUT_DIR = "input"
OUT_DIR = "out"
# large-v3 is the most accurate. Since you have an RTX 3070, we use cuda and float16
MODEL_SIZE = "large-v3" 
DEVICE = "cuda"
COMPUTE_TYPE = "float16"

def main():
    # Ensure directories exist
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    
    print(f"Loading {MODEL_SIZE} model on {DEVICE} with {COMPUTE_TYPE} precision...")
    # Initialize the model
    # Note: On the first run, this will download the model weights (approx 3GB for large-v3)
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print("Model loaded successfully!")
    
    # Supported audio extensions (add more if needed)
    audio_extensions = {".m4a", ".mp3", ".wav", ".flac", ".ogg", ".aac"}
    
    # Process each file in the input directory
    files_processed = 0
    for filename in os.listdir(INPUT_DIR):
        file_path = os.path.join(INPUT_DIR, filename)
        
        # Only process files with valid audio extensions
        if os.path.isfile(file_path):
            name, ext = os.path.splitext(filename)
            if ext.lower() in audio_extensions:
                out_path = os.path.join(OUT_DIR, f"{name}.txt")
                
                # Skip if already transcribed
                if os.path.exists(out_path):
                    print(f"Skipping '{filename}', output already exists at '{out_path}'.")
                    continue
                
                print(f"\nTranscribing '{filename}'...")
                start_time = time.time()
                
                # Transcribe the audio
                # Using language="fa" since you specified the speech is in Persian.
                # beam_size=5 is standard for good accuracy.
                segments, info = model.transcribe(file_path, beam_size=5, language="fa")
                
                print(f"Detected language '{info.language}' with probability {info.language_probability:.2f}")
                
                # Write the segments to the output file
                with open(out_path, "w", encoding="utf-8") as f_out:
                    for segment in segments:
                        text = segment.text.strip()
                        print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {text}")
                        f_out.write(text + "\n")
                        
                end_time = time.time()
                print(f"Finished transcribing '{filename}' in {end_time - start_time:.2f} seconds.")
                files_processed += 1
                
    if files_processed == 0:
        print(f"\nNo new audio files found in the '{INPUT_DIR}' folder to process.")
        print(f"Please put your .m4a files in the '{INPUT_DIR}' folder and run the script again.")
    else:
        print(f"\nSuccessfully processed {files_processed} files.")

if __name__ == "__main__":
    main()
