import numpy as np
import soundfile as sf

def apply_neural_steering_multi_ref(stft_list, distances, theta_1_list, theta_t_deg, sr=16000, n_fft=512):
    """
    Applies independent steering logic for a 4-mic system where each pair 
    may have a different reference (trained) angle.
    
    Args:
        stft_list: List of 4 complex arrays, each (K, T). [cite: 154]
        distances: List of 3 distances [d_01, d_02, d_03] in meters. 
        theta_1_list: List of 3 trained reference angles [theta_1_01, theta_1_02, theta_1_03] in degrees.
        theta_2_deg: The single target angle (theta_2) we want to steer the whole array toward. 
        sr: 16000 (Sampling Rate). [cite: 165]
        n_fft: 320 (FFT size). [cite: 157]
    """
    print(stft_list[0].shape)
    c = 343.0  # Speed of sound in m/s [cite: 93]
    theta_t = np.deg2rad(theta_t_deg) # Common target angle in radians 
    
    # f: Frequency bins (K,) where K = 161 for n_fft=320 [cite: 157]
    f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    
    # Y_m=1: Reference microphone (Channel 0) remains unchanged [cite: 100, 103]
    steered_stfts = [stft_list[0]]
    
    # Process each pair (0,1), (0,2), (0,3)
    for i in range(3):
        d = distances[i] # Distance for this specific pair 
        theta_1 = np.deg2rad(theta_1_list[i]) # Unique reference angle for this pair 
        Y_m = stft_list[i+1] # The STFT of the current microphone (m=2, 3, or 4) [cite: 108]
        
        # delta_psi: Phase shift to align theta_2 with this pair's theta_1 [cite: 105]
        # Formula: delta_psi = 2 * pi * f * (d/c) * (cos(theta_1) - cos(theta_2)) 
        delta_psi = 2 * np.pi * f * (d / c) * (np.cos(theta_1) - np.cos(theta_1+theta_t))
        
        # a_k: Complex steering vector (K,)
        a_k = np.exp(1j * delta_psi)
        
        # Y_tilde: Applying the phase shift to the spectrum 
        # Shape: (K, T) via broadcasting
        Y_tilde = Y_m * a_k[:, np.newaxis]
        
        steered_stfts.append(Y_tilde)
        
    return steered_stfts


# --- TEST SETUP ---

# 1. Load your 4-channel wav file
# Assumes file is 16kHz as required by the model
DIR = "./test_files/Reference/0_noisy_mc.wav"
audio_data, fs = sf.read(DIR) 
if fs != 16000:
    print("Warning: Paper architecture expects 16kHz audio.")
else:
    print("Ready to steer.")

# 2. Define System Parameters
n_fft = 512 # 
hop = 256   # 50% overlap 
window = np.sqrt(np.hanning(n_fft)) # Square-root Hann 

# 3. Geometry and Steering Targets
# Distances from Mic 0 to Mics 1, 2, 3
mic_distances = [0.0283, 0.0400, 0.0283] 
trained_refs = [225.0, 180.0, 135.0] 
# Desired focus angle (theta_2)
target_angle = 25.0

# 4. Convert Channels to STFT (Shape: 161 x Frames)
stft_list = []
for ch in range(4):
    channel_samples = audio_data[:, ch]
    # Simple framing and FFT
    frames = [np.fft.rfft(channel_samples[i:i+n_fft] * window) 
              for i in range(0, len(channel_samples)-n_fft, hop)]
    stft_list.append(np.array(frames).T)

# 5. Execute Steering
steered_output = apply_neural_steering_multi_ref(
    stft_list, 
    mic_distances, 
    trained_refs, 
    target_angle
)

print(f"Steering complete.")
print(f"Input Shape (Ch 0): {stft_list[0].shape}")
print(f"Steered Channels: {len(steered_output)}")