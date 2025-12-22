# Environment: sf-env (Python 3.10, Strawberry Fields)
# conda activate sf-env

import numpy as np
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' # Idk

from keras import utils
from keras import layers, initializers
from keras.models import Sequential  # Model type to be used

# For regression
import matplotlib.pyplot as plt
from scipy import stats
import random
np.random.seed(41)

from Fock_Boson_Sampler_Multimode import boson_Sampling_Run, unitary_Calculation
from joblib import Parallel, delayed
from tqdm import tqdm

def generate_sample(i, U, num_Modes, num_Photons=2):
        # Use Python's random or numpy; here we keep your style
        params = [np.pi/4, np.pi/4, 0, 0] #[random.uniform(0, 1) for _ in range(4)]
        U_init = unitary_Calculation(4) # Generate a new unitary that creates a random state in the first 4 modes
        probs, fidelity = boson_Sampling_Run(parameters=params, U_init = U_init, U_resservoir = U, num_Modes = num_Modes)

        X_i = np.array(probs, dtype="float32").flatten() # List of all state probabilities sampled
        y_i = float(fidelity) # Fidelity
        return X_i, y_i

if __name__ == "__main__":
    num_Train = 512
    num_Test  = 128
    n_samples = num_Train + num_Test

    num_Modes = 6
    U = unitary_Calculation(num_Modes) # Fixed reservoir
    X = []
    y = []

    # Parallel data generation
    results = Parallel(
        n_jobs=-1,        # -1 use all cores; or set to a 1 for debugging    !!!!!!!!!
        backend="loky"    # default, safe on most platforms
    )(
        delayed(generate_sample)(i, U, num_Modes)
        for i in tqdm(range(n_samples), desc="Generating samples")
    )

    X_list, y_list = zip(*results) # Unpack results

    # do the same concatenation
    X = np.stack(X_list, axis=0).astype("float32")
    y = np.array(y_list, dtype="float32").reshape(-1, 1)

    # Train / test split
    X_train = X[:num_Train]
    X_test  = X[num_Train:n_samples]

    y_train = y[:num_Train]
    y_test  = y[num_Train:n_samples]

    # Model: 1 layer linear regression into a single neuron
    model = Sequential()
    model.add(layers.Dense(1, input_shape=(X_train.shape[1],)) )
    model.add(layers.Activation('sigmoid'))

    model.compile(loss='mse', optimizer='adam', metrics=['mae']) # MAE: mean absolute error

    batch_size = 64
    epochs     = 5

    model.fit(X_train, y_train,
            batch_size=batch_size, epochs=epochs,
            verbose=0)

    score = model.evaluate(X_test, y_test)
    print('Test loss:', score[0]) # MSE
    print('Test error:', score[1]) # MAE