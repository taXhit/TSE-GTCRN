import h5py
import numpy as np
import os
import soundfile as sf
from tqdm import tqdm
import json
import sys

# --- HARD-CODED SETTINGS ---
# ▼▼▼ EDIT THESE PATHS TO MATCH YOURS ▼▼▼
# -----------------------------------------------------------------
# 1. Path to your JSON metadata file
#    (Used to get the list of test keys)
JSON_FILE_PATH = "./prep/test_theta_0_interf_2.json"

# 2. Path to your HDF5 data file
#    (This must match the file you just inspected)
HDF5_FILE_PATH = "./prep/test_theta_0_interf_2.hdf5"

# 3. Path to the folder where you want to save the .wav files
OUTPUT_DIR = "./scratch"

# 4. Which audio channel to save (e.g., 0 for the first microphone)
REFERENCE_CHANNEL_INDEX = 0

# 5. The sample rate for saving the .wav files
SAMPLE_RATE = 16000
# -----------------------------------------------------------------
# ▲▲▲ EDIT THESE PATHS TO MATCH YOURS ▲▲▲

# --- UPDATED: Data structure indices based on your correction ---
# HDF5 shape is (samples, 3, channels, time)
# Your definition:
#   Index 0 = Spatialized target signal (includes reverb)
#   Index 1 = Spatialized noise signal (sum of all interfering speakers)
#   Index 2 = Dry target signal (including the time-shift caused by the direct path)

SPATIALIZED_TARGET_IDX = 0
SPATIALIZED_NOISE_IDX = 1
DRY_TARGET_IDX = 2 # This is our desired clean signal
# ---------------------------------


def save_wav_normalized(file_path, data, sample_rate):
    """
    Saves audio data to a .wav file, normalizing it if necessary
    to prevent clipping.
    """
    max_val = np.max(np.abs(data))
    normalized_data = data
    
    if max_val > 1.0:
        print(f"    - Clipping detected! Max amplitude: {max_val:.2f}. Normalizing audio...")
        normalized_data = data / max_val
    elif max_val == 0:
        print(f"    - Warning: Audio is pure silence.")
        pass
        
    try:
        sf.write(file_path, normalized_data, sample_rate)
    except Exception as e:
        print(f"      - Error saving {file_path}: {e}")

def main():
    """
    Main function to extract and save audio data.
    """
    # --- 1. Setup paths and check files ---
    output_dir = OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory set to: {output_dir}")

    if not os.path.exists(JSON_FILE_PATH):
        print(f"Error: JSON file not found at '{JSON_FILE_PATH}'")
        sys.exit(1)
        
    if not os.path.exists(HDF5_FILE_PATH):
        print(f"Error: HDF5 file not found at '{HDF5_FILE_PATH}'")
        sys.exit(1)

    # --- 2. Load JSON metadata ---
    try:
        with open(JSON_FILE_PATH, 'r') as f:
            metadata = json.load(f)
        test_keys = list(metadata['test'].keys()) # e.g., ['0', '1', '2', ...]
        print(f"Found {len(test_keys)} test samples to export based on JSON file.")
    except Exception as e:
        print(f"Error reading JSON file at '{JSON_FILE_PATH}': {e}")
        sys.exit(1)

    # --- 3. Open HDF5 file and export ---
    try:
        with h5py.File(HDF5_FILE_PATH, 'r') as f:
            
            # Access the giant test dataset *once*
            if 'test' not in f or not isinstance(f['test'], h5py.Dataset):
                print(f"Error: '/test' dataset not found in {HDF5_FILE_PATH}.")
                sys.exit(1)
                
            test_dataset = f['test']
            print(f"Accessed /test dataset with shape: {test_dataset.shape}")
            
            # Check if JSON and HDF5 counts match
            num_samples_hdf5 = test_dataset.shape[0]
            num_samples_json = len(test_keys)
            
            if num_samples_hdf5 != num_samples_json:
                print(f"Warning: JSON file lists {num_samples_json} samples, but HDF5 file has {num_samples_hdf5} samples.")
                print(f"Will only export {min(num_samples_json, num_samples_hdf5)} samples.")

            # Loop from 0 up to the number of samples
            num_to_export = min(num_samples_json, num_samples_hdf5)
            
            for i in tqdm(range(num_to_export), desc="Exporting test samples"):
                key = test_keys[i] # Get the string name (e.g., '0')
                
                try:
                    # --- CORRECTED ACCESS METHOD ---
                    # Access by index: [sample_idx, signal_idx, channel_idx, time_idx]
                    
                    # 1. Get the spatialized target (e.g., shape 4, 192000)
                    target_audio_mc = test_dataset[i, SPATIALIZED_TARGET_IDX, :, :]
                    
                    # 2. Get the spatialized noise (e.g., shape 4, 192000)
                    noise_audio_mc = test_dataset[i, SPATIALIZED_NOISE_IDX, :, :]
                    
                    # 3. Get the "ground truth" dry target (e.g., shape 4, 192000)
                    clean_target_mc = test_dataset[i, DRY_TARGET_IDX, :, :]

                    # 4. Create the "noisy" mix by adding target and noise
                    #    This is what the model will receive as input.
                    noisy_mix_mc = target_audio_mc + noise_audio_mc
                    
                    # 5. Use all 4 channels (shape: 4, T)
                    noisy_mc = noisy_mix_mc                  # multichannel noisy
                    clean_mc = clean_target_mc               # multichannel clean

                    # 6. Define output paths
                    out_path_noisy = os.path.join(output_dir, f"{key}_noisy_mc.wav")
                    out_path_clean = os.path.join(output_dir, f"{key}_clean_mc.wav")

                    # 7. Save multichannel WAV (soundfile expects shape: (T, C))
                    #    And apply normalization for clipping safety.
                    save_wav_normalized(out_path_noisy, noisy_mc.T, SAMPLE_RATE)
                    save_wav_normalized(out_path_clean, clean_mc.T, SAMPLE_RATE)


                except Exception as e:
                    print(f"\nWarning: Skipping sample '{key}'. Error processing: {e}")

    except Exception as e:
        print(f"\nError opening HDF5 file at {HDF5_FILE_PATH}: {e}")
        sys.exit(1)

    print(f"\nExport complete. Files saved to: {output_dir}")

if __name__ == "__main__":
    main()