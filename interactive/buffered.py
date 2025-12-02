import sounddevice as sd
import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jrn
from node import Func
import threading
import time

# Audio settings
SAMPLE_RATE = 48000
BUFFER_SIZE = 64  # Increase buffer = more time to compute, slightly more latency (11.6ms)
CONTROL_RATE = SAMPLE_RATE // BUFFER_SIZE  # Update neural state once per buffer

# Initialize model
data_size = 128
model = Func(
    data_size=data_size,
    width_size=512,
    depth=4,
    key=jrn.PRNGKey(42)
)

# Shared state
class SynthState:
    def __init__(self):
        self.y = jnp.ones(data_size) * 0.1
        self.t = 0.0
        self.note_on = False
        self.lock = threading.Lock()
        self.prev_audio = 0.0  # For interpolation
        self.callback_count = 0  # Track callback count

state = SynthState()

# Simplified JIT-compiled buffer generation - buffer_size is static
@jax.jit(static_argnums=(2,))  # Mark buffer_size (3rd arg, index 2) as static
def generate_buffer(y_state, t_val, buffer_size):
    """Generate audio buffer - model called only once!"""
    # Call model once with current state
    t = jnp.array([t_val])
    dy = model(t, y_state, None)
    
    # Update state
    new_y = y_state + dy * 0.01
    
    # Project to audio (scalar)
    audio_value = jnp.tanh(jnp.mean(dy) * 3.0)  # Scale for audible output
    
    # Generate buffer of samples (repeat the value)
    audio = jnp.ones(buffer_size) * audio_value
    
    return audio, new_y

@jax.jit(static_argnums=(2,))
def frequency_buffer(y_state, t_val, buffer_size):
    """Generate audio buffer - neural state modulates oscillator frequency"""
    # Call model once with current state
    t = jnp.array([t_val])
    dy = model(t, y_state, None)
    
    # Update state
    new_y = y_state + dy * 0.01
    
    # Map neural state to frequency (e.g., 100-800 Hz)
    freq = 200.0 + jnp.tanh(jnp.mean(dy[:32])) * 300.0
    
    # Generate time array for this buffer
    t_samples = jnp.arange(buffer_size) / SAMPLE_RATE + t_val
    
    # Generate oscillator at that frequency
    audio = 0.3 * jnp.sin(2 * jnp.pi * freq * t_samples)
    
    return audio, new_y

@jax.jit(static_argnums=(2,))
def multiple_oscillator_buffer(y_state, t_val, buffer_size):
    """Generate audio buffer - multiple oscillators controlled by neural state"""
    t = jnp.array([t_val])
    dy = model(t, y_state, None)
    new_y = y_state + dy * 0.01
    
    # Map different parts of state to different frequencies
    freq1 = 200.0 + jnp.tanh(jnp.mean(dy[0:32])) * 200.0
    freq2 = 400.0 + jnp.tanh(jnp.mean(dy[32:64])) * 300.0
    freq3 = 600.0 + jnp.tanh(jnp.mean(dy[64:96])) * 400.0
    
    t_samples = jnp.arange(buffer_size) / SAMPLE_RATE + t_val
    
    # Mix three oscillators
    audio = 0.2 * (
        jnp.sin(2 * jnp.pi * freq1 * t_samples) +
        jnp.sin(2 * jnp.pi * freq2 * t_samples) * 0.5 +
        jnp.sin(2 * jnp.pi * freq3 * t_samples) * 0.3
    )
    
    return audio, new_y

@jax.jit(static_argnums=(2,))
def wavetable_buffer(y_state, t_val, buffer_size):
    """Generate audio buffer - neural state controls amplitude"""
    t = jnp.array([t_val])
    dy = model(t, y_state, None)
    new_y = y_state + dy * 0.01
    
    # Fixed carrier frequency
    carrier_freq = 440.0
    
    # Neural state controls amplitude/timbre
    amplitude = (jnp.tanh(jnp.mean(dy[:64])) + 1.0) * 0.3
    
    t_samples = jnp.arange(buffer_size) / SAMPLE_RATE + t_val
    
    # Carrier wave modulated by neural state
    audio = amplitude * jnp.sin(2 * jnp.pi * carrier_freq * t_samples)
    
    return audio, new_y

# Warmup compilation
print("Compiling...")
_, _ = generate_buffer(state.y, 0.0, BUFFER_SIZE)
print("Ready!")

# Pre-allocate silence buffer
silence = np.zeros(BUFFER_SIZE, dtype=np.float32)

# Audio callback
def audio_callback(outdata, frames, time_info, status):
    if status:
        print(f"Audio underflow/overflow: {status}", flush=True)
    
    # Quick check without lock first
    if not state.note_on:
        outdata[:, 0] = silence[:frames]
        return
    
    try:
        
        t0 = time.perf_counter()
        # audio_buffer, new_y = generate_buffer(state.y, state.t, frames)
        # audio_buffer.block_until_ready()
        
        # audio_buffer, new_y = frequency_buffer(state.y, state.t, frames)
        # audio_buffer.block_until_ready()

        # audio_buffer, new_y = multiple_oscillator_buffer(state.y, state.t, frames)
        # audio_buffer.block_until_ready()

        audio_buffer, new_y = wavetable_buffer(state.y, state.t, frames)
        audio_buffer.block_until_ready()

        # # Replace line 76-76 with:
        # t_array = np.arange(frames) / SAMPLE_RATE + state.t
        # audio_buffer = 0.3 * np.sin(2 * np.pi * 440 * t_array)  # 440 Hz test tone
        # new_y = state.y  # Keep state unchanged for test
        
        # Block until computation is complete
        t1 = time.perf_counter()
        
        # Calculate effective sampling frequency
        elapsed = t1 - t0
        if elapsed > 0:
            effective_freq = frames / elapsed
            # Modified to print only first buffer:
            state.callback_count += 1
            # if state.callback_count == 1:
            #     print(f"Samples made:  {frames:,.0f}", flush=True)
            #     print(f"Sampling freq: {effective_freq:,.0f} Hz (buffer time: {elapsed*1000:.2f} ms)", flush=True)
            # Print every 10 callbacks to avoid spam
            if state.callback_count % 100 == 0:
                print(f"Samples made:  {frames:,.0f}", flush=True)
                print(f"Sampling freq: {effective_freq:,.0f} Hz (buffer time: {elapsed*1000:.2f} ms)", flush=True)
        
        # Update state (quick, outside of generation)
        with state.lock:
            state.y = new_y
            state.t += frames / SAMPLE_RATE
        
        # Copy to output
        outdata[:, 0] = np.array(audio_buffer, dtype=np.float32)
    except Exception as e:
        print(f"Error in audio callback: {e}", flush=True)
        outdata[:, 0] = silence[:frames]

# Start audio stream with larger buffer
stream = sd.OutputStream(
    samplerate=SAMPLE_RATE,
    blocksize=BUFFER_SIZE,
    channels=1,
    callback=audio_callback,
    dtype='float32',
    latency='low',
    device=23  # Add this line to use Built-in Audio Analog Stereo
)

print(f"Starting audio stream (buffer: {BUFFER_SIZE}, latency: {BUFFER_SIZE/SAMPLE_RATE*1000:.1f}ms)")
stream.start()

# Main loop for keyboard input
print("Press 'a' to toggle note, 'q' to quit")
import sys
import select
import tty
import termios

old_settings = termios.tcgetattr(sys.stdin)
try:
    tty.setcbreak(sys.stdin.fileno())
    
    while True:
        if select.select([sys.stdin], [], [], 0.01)[0]:
            char = sys.stdin.read(1)
            
            if char == 'q':
                break
            elif char == 'a':
                with state.lock:
                    state.note_on = not state.note_on
                    state.callback_count = 0  # Reset counter
                    print(f"Note: {'ON' if state.note_on else 'OFF'}", flush=True)
        
        time.sleep(0.01)
        
finally:
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
    stream.stop()
    stream.close()
    print("Goodbye!")