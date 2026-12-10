import torch
import yaml
import argparse
import soundfile as sf
import numpy as np
import os
import glob
from tqdm import tqdm
import sys

# Import your model classes
try:
    from models.models import FTJNF
    from models.exp_jnf import JNFExp
except ImportError:
    print("Error: Could not import FTJNF or JNFExp.")
    print("Please run this script from your project's root directory (e.g., 'src/scripts/').")
    sys.exit(1)

# Suppress PyTorch warnings about STFT windowing
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='torch')

def save_wav_normalized(file_path, data, sample_rate):
    """
    Saves audio data to a .wav file, normalizing it if necessary
    to prevent clipping.
    """
    # Check the peak amplitude
    max_val = np.max(np.abs(data))
    
    # Create a normalized copy
    normalized_data = data
    
    if max_val > 1.0:
        # print(f"    - Clipping detected! Max amplitude: {max_val:.2f}. Normalizing audio...")
        normalized_data = data / max_val
    elif max_val == 0:
         # print(f"    - Warning: Audio is pure silence.")
         pass
        
    try:
        sf.write(file_path, normalized_data, sample_rate)
    except Exception as e:
        print(f"      - Error saving {file_path}: {e}")

def load_model_from_config(train_config_path, checkpoint_path):
    """
    Loads a FTJNF model from a training config file and a checkpoint.
    """
    # 1. Load Training Config
    if not os.path.exists(train_config_path):
        print(f"Error: Training config file not found at: {train_config_path}")
        sys.exit(1)
    with open(train_config_path) as f:
        train_config = yaml.safe_load(f)

    # 2. Get audio channel info from config
    try:
        num_audio_channels = train_config['data']['n_channels']
    except KeyError:
        print(f"ERROR: Your training config file ('{train_config_path}') must have 'n_channels' under 'data'.")
        sys.exit(1)
        
    model_in_channels = 2 * num_audio_channels
    print(f"Loading model with {num_audio_channels} audio channels ({model_in_channels} model input channels).")

    # 3. Instantiate the model *structure*
    # This uses the 'network' block from your training config
    model = FTJNF(**train_config['network'])

    # 4. Load the full experiment wrapper (JNFExp) from the checkpoint.
    # We pass 'model=model' so it loads the weights into our defined structure.
    # 'strict=False' allows us to load the model even if the checkpoint
    # has extra hyperparameters (like 'learning_rate') that we don't need for eval.
    try:
        exp = JNFExp(model=model,
                    stft_length=train_config['data'].get('stft_length_samples', 512),
                    stft_shift=train_config['data'].get('stft_shift_samples', 256),
                    **train_config['experiment'])
    except Exception as e:
        print(f"\n--- Error loading checkpoint ---")
        print(f"Error: {e}")
        print("This can happen if your config file and checkpoint do not match.")
        print(f"e.g., 'n_channels' in config ({num_audio_channels}) does not match the model that was trained.")
        print("Please ensure your config file matches the trained model's hyperparameters.")
        sys.exit(1)

    print(f"Successfully loaded model from {checkpoint_path}")
    
    # Also return the loaded training config, as main() will need it
    return exp, train_config

def load_audio(file_path, expected_channels, expected_sr=16000):
    """
    Loads a .wav file, checks SR/channels, and converts to tensor.
    """
    try:
        audio_data, sr = sf.read(file_path, dtype='float32')
    except Exception as e:
        print(f"Error reading audio file {file_path}: {e}")
        return None, 0

    if sr != expected_sr:
        print(f"Warning for file '{os.path.basename(file_path)}': ")
        print(f"  Input sample rate is {sr}Hz, but model expected {expected_sr}Hz. ")
        print("  This may lead to unexpected results. Re-sampling is recommended.")
        
    # Check shape
    if audio_data.ndim == 1:
        # print(f"Warning for file '{os.path.basename(file_path)}': ")
        # print(f"  Input audio is mono, but model expected {expected_channels}. Repeating channel.")
        audio_data = audio_data[:, np.newaxis]
        audio_data = np.repeat(audio_data, expected_channels, axis=1)
    
    elif audio_data.shape[1] != expected_channels:
        print(f"Error for file '{os.path.basename(file_path)}': ")
        print(f"  Model expects {expected_channels} channels, but audio file has {audio_data.shape[1]}.")
        return None, 0

    # Model expects [B, C, T_samples]
    # Current shape is [T_samples, C]
    # 1. Transpose to [C, T_samples]
    audio_data_t = audio_data.T
    # 2. Add batch dimension -> [1, C, T_samples]
    audio_tensor = torch.from_numpy(audio_data_t).unsqueeze(0)
    
    return audio_tensor, sr

def enhance_audio(exp_model, noisy_tensor, device):
    """
    Performs the enhancement using the loaded model.
    """
    # 1. Set model to eval mode and move to device
    exp_model.eval()
    exp_model.to(device)
    noisy_tensor = noisy_tensor.to(device)
    
    # 2. Run enhancement in no_grad block
    with torch.no_grad():
        # Get STFT (replicating logic from exp_jnf.py)
        # We pass noisy_tensor for all args since we only have noisy audio
        noisy_stft, _, _ = exp_model.get_stft_rep(noisy_tensor, noisy_tensor, noisy_tensor)
        
        # Stack real and imaginary parts [B, C, F, T] -> [B, 2*C, F, T]
        stacked_noisy_stft = torch.cat((torch.real(noisy_stft), torch.imag(noisy_stft)), dim=1)
        
        # Get the mask from the model
        # This calls exp_model.forward(), which calls model.forward()
        stacked_speech_mask = exp_model.forward(stacked_noisy_stft)
        
        # Un-stack the mask [B, 2, F, T] -> [B, F, T] (complex)
        speech_mask, _ = exp_model.get_complex_masks_from_stacked(stacked_speech_mask)

        # Get the reference channel STFT
        # exp_model.reference_channel is loaded from the checkpoint
        ref_noisy_stft = noisy_stft[:, exp_model.reference_channel, ...]
        
        # Apply the mask
        est_clean_stft = ref_noisy_stft * speech_mask
        
        # Convert back to time domain (ISTFT)
        est_clean_td, _ = exp_model.get_td_rep(est_clean_stft, est_clean_stft)

    # 3. Post-process the output
    # Remove batch dimension: [1, samples] -> [samples,]
    output_audio = est_clean_td.squeeze(0)
    # Move to CPU and convert to NumPy
    output_audio = output_audio.cpu().numpy()
    
    # Truncate to match original input length (STFT/iSTFT can add padding)
    original_length = noisy_tensor.shape[-1]
    output_audio = output_audio[:original_length]
    
    return output_audio

def main():
    # 1. --- MODIFIED: Setup argparse to get the *evaluation* config file ---
    parser = argparse.ArgumentParser(description="FTJNF Model Evaluation Script")
    parser.add_argument('--config', type=str, required=True, 
                        help="Path to the EVALUATION .yaml config file (e.g., config/eval_config.yaml)")
    args = parser.parse_args()

    # 2. --- MODIFIED: Load the evaluation config file ---
    if not os.path.exists(args.config):
        print(f"Error: Evaluation config file not found at: {args.config}")
        sys.exit(1)
    with open(args.config) as f:
        eval_config = yaml.safe_load(f)

    # 3. --- MODIFIED: Get all required paths *from* the eval_config ---
    try:
        train_config_path = eval_config['train_config_path']
        checkpoint_path = eval_config['checkpoint_path']
        input_dir = eval_config['input_wav_dir']
        output_dir = eval_config['output_wav_dir']
    except KeyError as e:
        print(f"Error: Missing key {e} in your evaluation config file '{args.config}'.")
        print("Please ensure 'train_config_path', 'checkpoint_path', 'input_wav_dir', and 'output_wav_dir' are all present.")
        sys.exit(1)


    # --- 1. Setup device --- (This was step 1 from the old main)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # --- 2. Load Model and Training Config ---
    # Now use the variables from eval_config
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint file not found at: {checkpoint_path}")
        sys.exit(1)
    exp_model, train_config = load_model_from_config(train_config_path, checkpoint_path)
    
    # --- 3. Find audio files ---
    # Use 'input_dir' variable
    if not os.path.exists(input_dir):
        print(f"Error: Input directory not found at: {input_dir}")
        sys.exit(1)
        
    # --- MODIFIED: Only find files ending in _noisy_ref.wav ---
    search_pattern = os.path.join(input_dir, "*_noisy_ref.wav")
    wav_files = glob.glob(search_pattern)
    
    if not wav_files:
        print(f"Error: No '*_noisy_ref.wav' files found in {input_dir}")
        sys.exit(1)
    print(f"Found {len(wav_files)} noisy .wav files to process.")

    # --- 4. Prepare output directory ---
    # Use 'output_dir' variable
    os.makedirs(output_dir, exist_ok=True)
    
    # --- 5. Get model parameters from training config ---
    expected_channels = train_config['data']['n_channels']
    expected_sr = train_config['data'].get('sample_rate', 16000)

    # --- 6. Process each file ---
    print(f"Processing files and saving to: {output_dir}")
    for wav_file in tqdm(wav_files, desc="Enhancing files"):
        file_name = os.path.basename(wav_file)
        
        # Load audio as tensor
        noisy_tensor, sr = load_audio(wav_file, expected_channels, expected_sr)
        if noisy_tensor is None:
            print(f"Skipping file {file_name} due to loading error.")
            continue
            
        # Enhance audio
        output_audio = enhance_audio(exp_model, noisy_tensor, device)

        # --- MODIFIED: Create cleaner output filename ---
        # e.g., "0_noisy_ref.wav" -> "0_enhanced.wav"
        base_name = file_name.replace("_noisy_ref.wav", "")
        output_name = f"{base_name}_enhanced.wav"
        output_path = os.path.join(output_dir, output_name)
        
        # Save the normalized enhanced audio
        save_wav_normalized(output_path, output_audio, sr)

    print(f"\nEnhancement complete. All files saved to: {output_dir}")

if __name__ == "__main__":
    main()