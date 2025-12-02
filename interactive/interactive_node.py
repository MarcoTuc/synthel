import sys
import pygame
import numpy as np
import time

import jax.numpy as jnp
import jax.random as jrn

from node import Func

import os
os.environ['JAX_DEFAULT_DTYPE_BITS'] = '16'  # or use explicit casting

data_size = 128

# Initialize the model
model = Func(
    data_size=data_size,
    width_size=256,
    depth=4,
    key=jrn.PRNGKey(42)
)

# Initialize pygame
pygame.init()
WIDTH, HEIGHT = 1200, 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Interactive Neural ODE Node")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 36)
big_font = pygame.font.Font(None, 72)
small_font = pygame.font.Font(None, 24)

# Initial state
y = jnp.ones(data_size) * 0.1
t = jnp.array([0.])
running = True
node_active = False

# For visualization history
history_length = 200
eval_time_history = [0.0] * history_length

# Performance tracking
eval_time_ms = 0.0
eval_frequency_hz = 0.0

# Main game loop
while running:
    # Handle events
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_d:
                node_active = True
        elif event.type == pygame.KEYUP:
            if event.key == pygame.K_d:
                node_active = False
    
    # Update y if node is active
    if node_active:
        eval_start = time.time()
        dy = model(t, y, None)
        eval_end = time.time()
        
        y = y + dy * 0.01  # Small step size for smooth animation
        
        # Calculate time and frequency
        eval_time = eval_end - eval_start
        eval_time_ms = eval_time * 1000.0  # Convert to milliseconds
        if eval_time > 0:
            eval_frequency_hz = 1.0 / eval_time
    
    # Update history
    eval_time_history.pop(0)
    eval_time_history.append(eval_time_ms)
    
    # Clear screen
    screen.fill((20, 20, 30))
    
    # Draw title
    title_text = font.render("Neural ODE Interactive Node", True, (200, 200, 200))
    screen.blit(title_text, (WIDTH // 2 - title_text.get_width() // 2, 20))
    
    # Draw data size info
    size_text = small_font.render(f"State Dimension: {data_size}", True, (150, 150, 150))
    screen.blit(size_text, (WIDTH // 2 - size_text.get_width() // 2, 60))
    
    # Draw instructions
    instruction_text = small_font.render("Hold 'D' to run the node", True, (150, 150, 150))
    screen.blit(instruction_text, (WIDTH // 2 - instruction_text.get_width() // 2, 90))
    
    # Draw status
    status_color = (100, 255, 100) if node_active else (255, 100, 100)
    status_text = "RUNNING" if node_active else "STOPPED"
    status_surface = small_font.render(f"Status: {status_text}", True, status_color)
    screen.blit(status_surface, (WIDTH // 2 - status_surface.get_width() // 2, 120))
    
    # ========== PERFORMANCE METRICS (PROMINENT) ==========
    metrics_y = 180
    
    # Evaluation Time
    time_color = (255, 100, 100) if eval_time_ms > 10 else (100, 255, 100)
    time_text = big_font.render(f"{eval_time_ms:.2f} ms", True, time_color)
    screen.blit(time_text, (WIDTH // 2 - time_text.get_width() // 2, metrics_y))
    time_label = small_font.render("Evaluation Time", True, (150, 150, 150))
    screen.blit(time_label, (WIDTH // 2 - time_label.get_width() // 2, metrics_y + 80))
    
    # Evaluation Frequency
    freq_y = metrics_y + 140
    freq_color = (255, 215, 0) if eval_frequency_hz > 0 else (100, 100, 100)
    freq_text = big_font.render(f"{eval_frequency_hz:.1f} Hz", True, freq_color)
    screen.blit(freq_text, (WIDTH // 2 - freq_text.get_width() // 2, freq_y))
    freq_label = small_font.render("Evaluation Frequency", True, (150, 150, 150))
    screen.blit(freq_label, (WIDTH // 2 - freq_label.get_width() // 2, freq_y + 80))
    # ========== END METRICS ==========
    
    # Draw time series of evaluation time (bottom)
    series_x = 50
    series_y = 500
    series_width = WIDTH - 100
    series_height = 150
    
    series_title = small_font.render("Evaluation Time over time:", True, (200, 200, 100))
    screen.blit(series_title, (series_x, series_y - 30))
    
    # Draw time series
    if len(eval_time_history) > 1:
        hist_min = min(eval_time_history)
        hist_max = max(eval_time_history)
        hist_range = hist_max - hist_min if hist_max != hist_min else 1.0
        
        for i in range(len(eval_time_history) - 1):
            x1 = series_x + (i / history_length) * series_width
            x2 = series_x + ((i + 1) / history_length) * series_width
            
            # Normalize to fit in display area
            y1 = series_y + series_height - ((eval_time_history[i] - hist_min) / hist_range) * series_height
            y2 = series_y + series_height - ((eval_time_history[i + 1] - hist_min) / hist_range) * series_height
            
            pygame.draw.line(screen, (255, 100, 100), (x1, y1), (x2, y2), 2)
    
    # Draw time series border
    pygame.draw.rect(screen, (100, 100, 100), (series_x, series_y, series_width, series_height), 2)
    
    # Draw min/max labels for the graph
    if len(eval_time_history) > 1:
        hist_min = min(eval_time_history)
        hist_max = max(eval_time_history)
        min_label = small_font.render(f"{hist_min:.2f} ms", True, (150, 150, 150))
        max_label = small_font.render(f"{hist_max:.2f} ms", True, (150, 150, 150))
        screen.blit(min_label, (series_x - 80, series_y + series_height - 10))
        screen.blit(max_label, (series_x - 80, series_y))
    
    # Update display
    pygame.display.flip()
    clock.tick(60)  # 60 FPS

pygame.quit()
sys.exit()