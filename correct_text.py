import os
import json
import urllib.request
import urllib.error

# Configuration
INPUT_DIR = "out"
OUT_DIR = "out_corrected"
MODEL_NAME = "gemma4:latest"
OLLAMA_URL = "http://localhost:11434/api/generate"

# A strict prompt to ensure only spelling is fixed without changing sentence structure or adding fluff.
PROMPT_TEMPLATE = """You are an expert Persian proofreader. Your task is to correct spelling errors in the following transcribed Persian speech.

CRITICAL RULES:
1. ONLY fix spelling and obvious transcription errors based on context (e.g., "اکاسی" -> "عکاسی", "زبط" -> "ضبط", "تصفیل" -> "تصویر", "نگاتیف" -> "نگاتیو").
2. DO NOT change the structure of the sentences or rewrite them.
3. Maintain the exact same number of lines and line breaks.
4. Keep the conversational tone. If a word is spoken colloquially, just fix its spelling (e.g. "میخواییم" -> "می‌خوایم").
5. DO NOT add any extra text, explanations, or conversational greetings. Output ONLY the corrected Persian text.

Text to correct:

{text}"""

def correct_text_chunk(text_chunk):
    prompt = PROMPT_TEMPLATE.format(text=text_chunk)
    
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0 # Strict and deterministic output
        }
    }
    
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(OLLAMA_URL, data=data, headers={'Content-Type': 'application/json'})
    
    try:
        with urllib.request.urlopen(req, timeout=120.0) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result.get("response", "").strip()
    except urllib.error.URLError as e:
        print(f"Error communicating with Ollama: {e}")
        return text_chunk # Return original if it fails

def main():
    if not os.path.exists(INPUT_DIR):
        print(f"Directory '{INPUT_DIR}' not found. Please run the transcription script first.")
        return
        
    os.makedirs(OUT_DIR, exist_ok=True)
    
    # Process files
    for filename in os.listdir(INPUT_DIR):
        if not filename.endswith(".txt"):
            continue
            
        input_path = os.path.join(INPUT_DIR, filename)
        output_path = os.path.join(OUT_DIR, filename)
        
        if os.path.exists(output_path):
            print(f"Skipping '{filename}', already corrected.")
            continue
            
        print(f"Correcting '{filename}' using {MODEL_NAME}...")
        
        with open(input_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            
        # Process in chunks of 20 lines to give the model context without overwhelming it
        chunk_size = 20
        corrected_lines = []
        
        for i in range(0, len(lines), chunk_size):
            chunk = lines[i:i+chunk_size]
            chunk_text = "".join(chunk).strip()
            
            if not chunk_text:
                continue
                
            print(f"  Processing lines {i+1} to {min(i+chunk_size, len(lines))}...")
            corrected_chunk = correct_text_chunk(chunk_text)
            corrected_lines.append(corrected_chunk)
            
        # Save to output
        with open(output_path, "w", encoding="utf-8") as f:
            # Re-join with newlines to match the original segment separations
            f.write("\n".join(corrected_lines) + "\n")
            
        print(f"Finished correcting '{filename}'. Saved to '{OUT_DIR}'.")

if __name__ == "__main__":
    main()
