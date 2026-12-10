# import h5py
# import numpy as np
# import os
# import sys

# def inspect_hdf5(filename):
#     """
#     Recursively prints the structure and contents of an HDF5 file.
#     """
#     if not os.path.exists(filename):
#         print(f"Error: File '{filename}' not found.")
#         return

#     print(f"\n--- INSPECTING: {filename} ---")
    
#     try:
#         with h5py.File(filename, 'r') as f:
            
#             # Recursive function to walk the tree
#             def print_structure(name, obj):
#                 # Indent based on depth in hierarchy
#                 depth = name.count('/')
#                 indent = "  " * depth
                
#                 if isinstance(obj, h5py.Group):
#                     print(f"{indent}📂 Group: {name}")
                
#                 elif isinstance(obj, h5py.Dataset):
#                     print(f"{indent}📄 Dataset: {name}")
#                     print(f"{indent}   Shape: {obj.shape}")
#                     print(f"{indent}   Type:  {obj.dtype}")
                    
#                     # --- DATA PREVIEW ---
#                     # Check if it's a scalar or array
#                     if obj.shape == ():
#                         print(f"{indent}   Value: {obj[()]}")
#                     else:
#                         # Grab a small slice to preview
#                         data = obj[...]
                        
#                         # If huge, just show statistics or first few items
#                         if data.size > 5:
#                             flat_data = data.flatten()
#                             print(f"{indent}   Preview: {flat_data[:5]} ... (Min: {np.min(data)}, Max: {np.max(data)})")
#                         else:
#                             print(f"{indent}   Data: {data}")
                    
#                     print("-" * 40)

#             # Start walking from the root
#             f.visititems(print_structure)
            
#     except Exception as e:
#         print(f"Failed to open file: {e}")

# if __name__ == "__main__":
#     # You can pass the filename as an argument: python check_h5.py my_data.h5
#     target_file = ".\prep\prep_mix_ch4_sp5_small.hdf5"
#     inspect_hdf5(target_file)



import torch
import soundfile as sf
import numpy as np

# --- HARD-CODED FILE PATHS ---
DRY_REFERENCE_PATH = "./scratch/sample_1_dry.wav"
ENHANCED_AUDIO_PATH = "./scratch/sample_1_enhanced.wav"
# -----------------------------

def compute_global_si_sdr(est_clean_td, clean_td):
    """
    Replicated from EnhancementExp.
    Expects tensors of shape (Channels, Samples).
    """
    def si_sdr_inner(s, s_hat):
        # alpha = <s_hat, s> / <s, s>
        alpha = torch.einsum('cs,cs->c', s_hat, s) / (torch.einsum('cs,cs->c', s, s) + 1e-14)
        scaled_ref = torch.unsqueeze(alpha, dim=1) * s
        
        # SI-SDR formula: 10 * log10(Signal Power / Error Power)
        sdr = 10 * torch.log10(torch.einsum('cs,cs->c', scaled_ref, scaled_ref) / (
                    torch.einsum('cs,cs->c', scaled_ref - s_hat, scaled_ref - s_hat) + 1e-14))
        return sdr

    return si_sdr_inner(clean_td, est_clean_td)

def main():
    # 1. Load the audio files
    try:
        dry_audio, fs_ref = sf.read(DRY_REFERENCE_PATH)
        enh_audio, fs_est = sf.read(ENHANCED_AUDIO_PATH)
    except Exception as e:
        print(f"Error: Could not read files. {e}")
        return

    if fs_ref != fs_est:
        print(f"Warning: Sample rate mismatch! {fs_ref}Hz vs {fs_est}Hz")


    # 2. Slice for first 6 seconds
    # samples = seconds * sample_rate
    num_samples_to_check = 3 * fs_ref 
    
    # Ensure we don't try to slice more than the file actually has
    slice_end = min(num_samples_to_check, len(dry_audio), len(enh_audio))
    
    # Slice the arrays (Assuming shape is [Samples, Channels] from sf.read)
    dry_audio = dry_audio[:slice_end]
    enh_audio = enh_audio[:slice_end]


    # 2. Format to (Channels, Samples)
    # soundfile loads as (Samples, Channels); we transpose to (Channels, Samples)
    if dry_audio.ndim == 1:
        dry_audio = dry_audio[np.newaxis, :]
    else:
        dry_audio = dry_audio.T
        
    if enh_audio.ndim == 1:
        enh_audio = enh_audio[np.newaxis, :]
    else:
        enh_audio = enh_audio.T

    # 3. Synchronize Lengths
    # Vectors must be the same size for the dot product in einsum
    min_len = min(dry_audio.shape[1], enh_audio.shape[1])
    dry_audio = dry_audio[:, :min_len]
    enh_audio = enh_audio[:, :min_len]

    # 4. Convert to Float32 Tensors
    # This prevents the 'expected scalar type Float but found Double' error
    dry_tensor = torch.from_numpy(dry_audio).to(torch.float32)
    enh_tensor = torch.from_numpy(enh_audio).to(torch.float32)

    # 5. Compute SI-SDR
    si_sdr_val = compute_global_si_sdr(enh_tensor, dry_tensor)
    
    print(f"\nComparing:")
    print(f"  Ref: {DRY_REFERENCE_PATH}")
    print(f"  Est: {ENHANCED_AUDIO_PATH}")
    print(f"{'='*30}")
    print(f"SI-SDR: {si_sdr_val.mean().item():.4f} dB")

if __name__ == "__main__":
    main()