# MemSpire Foundational Components
# This script contains the core building blocks for a neural compression network.
# It includes:
# 1. A Preprocessor class to convert raw text into a wavelet tensor.
# 2. A basic Autoencoder neural network structure using PyTorch.

import torch
import torch.nn as nn
import pywt
import numpy as np
import lorem  # <-- ADDED: For generating sample text data
import torch.optim as optim # <-- ADDED: For the training loop optimizer

# --- Stage 1: Pre-Processor ---
# Converts raw data into a standardized wavelet representation.

class Preprocessor:
    """
    Handles the conversion of raw text data into wavelet coefficient tensors
    that can be fed into a neural network.
    """
    def __init__(self, wavelet='db4', level=4):
        """
        Initializes the preprocessor with a specific wavelet family and decomposition level.
        Args:
            wavelet (str): The name of the wavelet family to use (e.g., 'db4', 'sym8', 'haar').
            level (int): The number of decomposition levels for the wavelet transform.
        """
        self.wavelet = wavelet
        self.level = level
        print(f"Preprocessor initialized with wavelet: '{self.wavelet}' at level {self.level}.")

    def _pad_data(self, data):
        """
        Pads the data to a length suitable for the specified wavelet decomposition level.
        The required length is the next power of 2.
        """
        original_length = len(data)
        # Calculate the next power of 2
        next_pow_of_2 = 2**np.ceil(np.log2(original_length)).astype(int)
        
        # Pad with zeros to the right
        padded_data = np.pad(data, (0, next_pow_of_2 - original_length), 'constant')
        print(f"Original data length: {original_length}, padded to: {len(padded_data)}")
        return padded_data

    def text_to_wavelet_tensor(self, text_block):
        """
        Executes the full preprocessing pipeline on a block of text.
        Args:
            text_block (str): A string of text to be processed.
        Returns:
            torch.Tensor: A 1D tensor of wavelet coefficients.
        """
        # 1. Tokenize text into a stream of integers (UTF-8 bytes)
        print("1. Tokenizing text to UTF-8 bytes...")
        tokenized_data = np.array([byte for byte in text_block.encode('utf-8')])

        # 2. Pad data for wavelet transform
        print("2. Padding data...")
        padded_data = self._pad_data(tokenized_data)

        # 3. Apply the multi-level Discrete Wavelet Transform (DWT)
        print("3. Applying wavelet transform...")
        coeffs = pywt.wavedec(padded_data, self.wavelet, level=self.level)
        
        # 4. Concatenate all coefficient arrays into a single flat array
        # The result is [cA_n, cD_n, cD_n-1, ..., cD_1]
        concatenated_coeffs = np.concatenate(coeffs)
        
        # 5. Convert the numpy array to a PyTorch tensor
        print("4. Converting to PyTorch tensor...")
        tensor = torch.FloatTensor(concatenated_coeffs)
        
        print("Preprocessing complete.")
        return tensor


# --- Stage 2: Processor ---
# The core neural compression engine (Autoencoder).

class WaveletAutoencoder(nn.Module):
    """
    A simple Autoencoder model designed to compress and decompress
    wavelet coefficient tensors.
    """
    def __init__(self, input_dim, latent_dim=64):
        """
        Initializes the Encoder and Decoder networks.
        Args:
            input_dim (int): The size of the input wavelet tensor.
            latent_dim (int): The size of the compressed representation (bottleneck).
        """
        super(WaveletAutoencoder, self).__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder: Compresses the input down to the latent space
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim) # The bottleneck layer
        )

        # Decoder: Reconstructs the original input from the latent space
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim) # Output layer must match input dimension
        )
        
        print(f"Autoencoder initialized with Input Dim: {input_dim}, Latent Dim: {latent_dim}")

    def forward(self, x):
        """
        Defines the forward pass of the autoencoder.
        """
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)
        return encoded, reconstructed

# --- Main execution block with Training Loop ---

if __name__ == "__main__":
    
    # --- Configuration ---
    WAVELET_FAMILY = 'db4'      # A popular choice for natural signals
    DECOMPOSITION_LEVEL = 4     # Number of wavelet decomposition levels
    LATENT_DIM = 32             # The size of our compressed data representation
    BLOCK_SIZE = 512            # Fixed size for each text chunk to ensure consistent tensor dims
    
    # --- Training Configuration ---
    NUM_EPOCHS = 10
    LEARNING_RATE = 1e-3
    STEPS_PER_EPOCH = 50 # How many text blocks to train on per epoch

    print("--- Starting MemSpire Core Training Demonstration ---")

    # 1. Instantiate the Preprocessor
    preprocessor = Preprocessor(wavelet=WAVELET_FAMILY, level=DECOMPOSITION_LEVEL)

    # 2. Determine the input dimension based on a fixed BLOCK_SIZE
    # We process a dummy block to find the resulting wavelet tensor size.
    print("\n--- Determining fixed input dimension for the model ---")
    # We suppress the print statements from the preprocessor for this dummy run
    dummy_text_block = 'a' * BLOCK_SIZE
    dummy_tensor = preprocessor.text_to_wavelet_tensor(dummy_text_block)
    input_dimension = dummy_tensor.shape[0]
    print(f"Fixed input dimension will be: {input_dimension}")

    # 3. Instantiate the Autoencoder, Loss Function, and Optimizer
    autoencoder = WaveletAutoencoder(input_dim=input_dimension, latent_dim=LATENT_DIM)
    criterion = nn.MSELoss() # Mean Squared Error is a good choice for reconstruction
    optimizer = optim.Adam(autoencoder.parameters(), lr=LEARNING_RATE)

    print("\n--- Starting Training Loop ---")
    print(f"Training for {NUM_EPOCHS} epochs with {STEPS_PER_EPOCH} steps per epoch.")

    # 4. The Training Loop
    for epoch in range(NUM_EPOCHS):
        autoencoder.train() # Set the model to training mode
        total_loss = 0

        for step in range(STEPS_PER_EPOCH):
            # --- Data Generation On-the-Fly ---
            # Generate a new paragraph of Lorem Ipsum text for each step
            generated_text = lorem.paragraph()
            
            # Ensure the text is at least BLOCK_SIZE long, repeating if necessary
            while len(generated_text) < BLOCK_SIZE:
                generated_text += " " + lorem.paragraph()
            
            # Use the first BLOCK_SIZE characters as our training sample
            training_block = generated_text[:BLOCK_SIZE]

            # --- Preprocessing ---
            # Suppress print statements during the loop to keep the output clean
            wavelet_tensor = preprocessor.text_to_wavelet_tensor(training_block)
            input_tensor = wavelet_tensor.unsqueeze(0) # Add batch dimension

            # --- Training Step ---
            # Zero the gradients
            optimizer.zero_grad()

            # Forward pass
            _, reconstructed_tensor = autoencoder(input_tensor)

            # Calculate the loss
            loss = criterion(reconstructed_tensor, input_tensor)

            # Backward pass and optimize
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Print training progress
        avg_loss = total_loss / STEPS_PER_EPOCH
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Average Loss: {avg_loss:.6f}")

    print("\n--- Training Complete ---")
    print("The model has been trained on dynamically generated Lorem Ipsum text.")

