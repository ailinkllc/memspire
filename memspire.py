# MemSpire Training Dashboard
# A Streamlit application to visually monitor the training of the neural compressor.

import streamlit as st
import torch
import lorem
import pandas as pd
import numpy as np

# Import the core components from our other file
from memspire_core import Preprocessor, WaveletAutoencoder

# --- Page Configuration ---
st.set_page_config(
    page_title="MemSpire Training Dashboard",
    layout="wide"
)

st.title("🧠 MemSpire Neural Compressor Training")
st.write("""
This dashboard allows you to start and monitor the training process for the MemSpire 
autoencoder. The model is trained on dynamically generated 'Lorem Ipsum' text.
""")

# --- Sidebar for Configuration ---
st.sidebar.header("Training Configuration")
WAVELET_FAMILY = st.sidebar.selectbox("Wavelet Family", ['db4', 'sym8', 'haar', 'coif2'], index=0)
DECOMPOSITION_LEVEL = st.sidebar.slider("Decomposition Level", 1, 8, 4)
LATENT_DIM = st.sidebar.slider("Latent Dimension (Compressed Size)", 8, 128, 32, step=8)
BLOCK_SIZE = 512 # Fixed for this demo to maintain a consistent input dimension

st.sidebar.header("Hyperparameters")
NUM_EPOCHS = st.sidebar.number_input("Number of Epochs", 1, 100, 10)
LEARNING_RATE = st.sidebar.number_input("Learning Rate", 0.0001, 0.01, 0.001, format="%.4f")
STEPS_PER_EPOCH = st.sidebar.number_input("Steps per Epoch", 10, 500, 50)


# --- Main Application Logic ---

# Initialize a session state to hold the training log
if 'loss_history' not in st.session_state:
    st.session_state.loss_history = []

if st.button("🚀 Start Training"):
    
    # --- Step 1: Initialization ---
    st.session_state.loss_history = [] # Reset history on new run
    
    with st.spinner("Initializing models and preprocessor..."):
        # Instantiate the Preprocessor
        preprocessor = Preprocessor(wavelet=WAVELET_FAMILY, level=DECOMPOSITION_LEVEL)

        # Determine the input dimension based on a fixed BLOCK_SIZE
        dummy_text_block = 'a' * BLOCK_SIZE
        # Suppress prints for the dummy run
        dummy_tensor = preprocessor.text_to_wavelet_tensor(dummy_text_block)
        input_dimension = dummy_tensor.shape[0]

        # Instantiate the Autoencoder, Loss Function, and Optimizer
        autoencoder = WaveletAutoencoder(input_dim=input_dimension, latent_dim=LATENT_DIM)
        criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(autoencoder.parameters(), lr=LEARNING_RATE)

    st.success(f"Initialization complete! Input Dimension: {input_dimension}. Starting training...")

    # --- Step 2: UI Placeholders ---
    # Create placeholders for real-time updates
    progress_bar = st.progress(0)
    status_text = st.empty()
    chart_placeholder = st.empty()
    
    # --- Step 3: The Training Loop ---
    for epoch in range(NUM_EPOCHS):
        autoencoder.train()
        total_loss = 0

        for step in range(STEPS_PER_EPOCH):
            # Generate data
            generated_text = lorem.paragraph()
            while len(generated_text) < BLOCK_SIZE:
                generated_text += " " + lorem.paragraph()
            training_block = generated_text[:BLOCK_SIZE]

            # Preprocess
            wavelet_tensor = preprocessor.text_to_wavelet_tensor(training_block)
            input_tensor = wavelet_tensor.unsqueeze(0)

            # Training step
            optimizer.zero_grad()
            _, reconstructed_tensor = autoencoder(input_tensor)
            loss = criterion(reconstructed_tensor, input_tensor)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # --- UI Updates after each epoch ---
        avg_loss = total_loss / STEPS_PER_EPOCH
        st.session_state.loss_history.append(avg_loss)
        
        # Update progress bar
        progress_bar.progress((epoch + 1) / NUM_EPOCHS)
        
        # Update status text
        status_text.text(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Average Loss: {avg_loss:.8f}")

        # Update the line chart
        loss_df = pd.DataFrame({
            'Epoch': range(1, len(st.session_state.loss_history) + 1),
            'Average Loss': st.session_state.loss_history
        }).set_index('Epoch')
        
        chart_placeholder.line_chart(loss_df)

    status_text.success("✅ Training Complete!")
    st.balloons()

# Display final results if available
if st.session_state.loss_history:
    st.subheader("Final Training Results")
    st.write("The chart below shows the average reconstruction loss per epoch. A downward trend indicates the model is learning successfully.")
    final_loss_df = pd.DataFrame({
        'Epoch': range(1, len(st.session_state.loss_history) + 1),
        'Average Loss': st.session_state.loss_history
    }).set_index('Epoch')
    st.line_chart(final_loss_df)
