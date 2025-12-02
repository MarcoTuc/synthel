import time

import jax.numpy as jnp
import jax.random as jrn

from node import Func


data_size = 128

# Initialize the model
model = Func(
    data_size=data_size,
    width_size=512,
    depth=4,
    key=jrn.PRNGKey(42)
)
t = jnp.array([0.])
y = jnp.ones(data_size) * 0.1

num_steps = int(44e3)

t0 = time.time()
for step in range(num_steps):
    dy = model(t, y, None)
t1 = time.time()

elapsed_time = t1 - t0
print(f"Time taken for {num_steps} steps: {elapsed_time:.4f} seconds")
print(f"Sampling frequency: {num_steps/elapsed_time}")