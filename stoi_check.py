import os
import librosa
import numpy as np
from pystoi import stoi

# Update these paths to your actual local directories
CLEAN_DIR = './test_files/Reference'      # Contains <number>_clean_mc.wav
PROCESSED_DIR = './test_files/GTCRN'   # Contains <number>_enhanced.wav
SAMPLE_RATE = 16000                   # Matches TSE-GTCRN [cite: 93]

def run_batch_stoi(clean_dir, processed_dir, sr):
    scores = []
    
    # Get all enhanced files
    enhanced_files = [f for f in os.listdir(processed_dir) if f.endswith('.wav')]
    print(f"Found {len(enhanced_files)} enhanced files. Starting STOI calculation...")

    for enh_name in enhanced_files:
        # Extract the ID (the <number> part before the first underscore)
        file_id = enh_name.split('_')[0]
        
        # Construct the expected clean filename
        clean_name = f"{file_id}_clean_mc.wav"
        clean_path = os.path.join(clean_dir, clean_name)
        enh_path = os.path.join(processed_dir, enh_name)

        if not os.path.exists(clean_path):
            print(f"Skipping ID {file_id}: Reference {clean_name} not found.")
            continue

        try:
            # Load audio (using librosa to ensure 16kHz [cite: 93])
            ref, _ = librosa.load(clean_path, sr=sr)
            deg, _ = librosa.load(enh_path, sr=sr)

            # Alignment: Ensure both signals are exactly the same length
            min_len = min(len(ref), len(deg))
            score = stoi(ref[:min_len], deg[:min_len], sr, extended=True)
            
            scores.append(score)
            print(f"ID {file_id}: ESTOI = {score:.4f}")
            
        except Exception as e:
            print(f"Error processing ID {file_id}: {e}")

    if scores:
        final_avg = np.mean(scores)
        final_std = np.std(scores)
        print(f"\n" + "="*20)
        print(f"Average ESTOI: {final_avg:.4f}")
        print(f"Std Deviation: {final_std:.4f}")
        print("="*20)
        return final_avg
    
    return None

if __name__ == "__main__":
    run_batch_stoi(CLEAN_DIR, PROCESSED_DIR, SAMPLE_RATE)