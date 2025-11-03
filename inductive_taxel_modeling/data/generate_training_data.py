import os
import pandas as pd
import numpy as np
import GPy
import pickle
import argparse
import logging
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm  # Import tqdm for progress bar

# Use absolute imports for our package
from inductive_taxel_modeling.utils import setup_logger

def get_random_step(current_point, prev_direction, ranges, step_mean_ratio, step_std_ratio, direction_change_factor):
    """
    Generates a single random step, applying inertia.
    """
    dims = len(current_point)
    
    # 1. Generate a new random direction vector (each component -1 to 1)
    new_direction = np.random.rand(dims) * 2 - 1
    
    # 2. Combine with previous direction (inertia)
    # This makes the movement smoother
    combined_direction = prev_direction * direction_change_factor + new_direction * (1 - direction_change_factor)
    combined_direction /= np.linalg.norm(combined_direction)  # Normalize
    
    # 3. Generate a random step size based on % of total range
    full_ranges = np.array([r[1] - r[0] for r in ranges])
    step_size = np.random.normal(loc=step_mean_ratio, scale=step_std_ratio)
    step_size = np.clip(step_size, 0.01, step_mean_ratio + 3 * step_std_ratio) # Ensure positive
    
    # 4. Calculate the step vector
    step_vector = combined_direction * step_size * full_ranges
    
    return step_vector, combined_direction

def generate_sequences(gp_model, scaler, k, n, step_mean_ratio, step_std_ratio, direction_change_factor, ranges):
    """
    Main loop to generate random walk sequences and predict inductance.
    """
    logger = logging.getLogger("inductive_taxel_modeling")
    
    # Define boundary ranges [[x_min, x_max], [y_min, y_max], ...]
    boundary_ranges = [
        (ranges['x'][0], ranges['x'][1]),
        (ranges['y'][0], ranges['y'][1]),
        (ranges['z'][0], ranges['z'][1]),
        (ranges['theta'][0], ranges['theta'][1])
    ]
    
    # Start at the center
    start_point = np.array([
        (ranges['x'][0] + ranges['x'][1]) / 2,
        (ranges['y'][0] + ranges['y'][1]) / 2,
        (ranges['z'][0] + ranges['z'][1]) / 2,
        (ranges['theta'][0] + ranges['theta'][1]) / 2
    ])
    
    prev_direction = np.random.rand(4) * 2 - 1
    prev_direction /= np.linalg.norm(prev_direction)
    
    all_sequences = [] # To store position sequences
    all_inductances = [] # To store inductance sequences

    logger.info(f"Generating {n} valid sequences of length {k}...")
    
    # Use tqdm for a nice progress bar
    pbar = tqdm(total=n, desc="Generating Sequences")
    while len(all_sequences) < n:
        current_sequence_points = []
        current_point = np.copy(start_point)
        is_valid_sequence = True
        
        for _ in range(k):
            # 1. Get a random step
            step_vector, new_direction = get_random_step(
                current_point, prev_direction, boundary_ranges, 
                step_mean_ratio, step_std_ratio, direction_change_factor
            )
            
            # 2. Update direction and point
            prev_direction = new_direction
            next_point = current_point + step_vector
            
            # 3. Boundary Check: Check if next_point is within all ranges
            is_valid_step = True
            for dim_idx, (min_val, max_val) in enumerate(boundary_ranges):
                if not (min_val <= next_point[dim_idx] <= max_val):
                    is_valid_step = False
                    break # This step is invalid
            
            if is_valid_step:
                current_point = next_point
                current_sequence_points.append(current_point)
            else:
                # This sequence is invalid as it hit a wall
                is_valid_sequence = False
                # Restart the walk from a random new position
                start_point = np.array([np.random.uniform(r[0], r[1]) for r in boundary_ranges])
                prev_direction = np.random.rand(4) * 2 - 1
                prev_direction /= np.linalg.norm(prev_direction)
                break # Break inner loop (this sequence failed)

        # 4. If the sequence was valid (k steps, no walls), predict inductance
        if is_valid_sequence:
            try:
                # Convert list of arrays to a 2D numpy array (k, 4)
                points_to_predict = np.array(current_sequence_points)
                
                # Scale the data using the loaded scaler
                points_to_predict_scaled = scaler.transform(points_to_predict)
                
                # GP prediction
                predicted_mean, _ = gp_model.predict(points_to_predict_scaled)
                
                # Store the results
                all_sequences.append(points_to_predict.tolist())
                all_inductances.append(predicted_mean.flatten().tolist()) # Flatten from (k, 1) to (k,)
                
                # Update progress bar
                pbar.update(1)
                
                # Set the next walk's start point to this sequence's end point
                start_point = np.copy(current_point)
                
            except Exception as e:
                logger.error(f"Error during GP prediction: {e}")
                # Restart from a random point if prediction fails
                start_point = np.array([np.random.uniform(r[0], r[1]) for r in boundary_ranges])

    pbar.close()
    
    # 5. Create final DataFrame
    # Note: We store lists/arrays directly, which Parquet handles beautifully
    final_df = pd.DataFrame({
        'sequence': all_sequences,
        'inductance': all_inductances
    })
    
    return final_df

def main(model_path, scaler_path, output_file, k, n):
    """
    Main function to load GP model and generate training data.
    """
    # Setup logger
    setup_logger()
    logger = logging.getLogger("inductive_taxel_modeling")
    
    # --- Define Ranges (from original script's CONFIG) ---
    # These could also be moved to argparse or a config file later
    ranges = {
        'x': (-2.0, 2.0),
        'y': (-2.0, 2.0),
        'z': (0.0, 3.0),
        'theta': (-45.0, 45.0)
    }
    step_mean_ratio = 0.08
    step_std_ratio = 0.02
    direction_change_factor = 0.5
    
    # --- 1. Load GP Model and Scaler ---
    logger.info(f"Loading GP model from: {model_path}")
    try:
        with open(model_path, 'rb') as f:
            gp_model = pickle.load(f)
    except FileNotFoundError:
        logger.error(f"Model file not found: {model_path}")
        return
    except Exception as e:
        logger.error(f"Error loading GP model: {e}")
        return

    logger.info(f"Loading Scaler from: {scaler_path}")
    try:
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
    except FileNotFoundError:
        logger.error(f"Scaler file not found: {scaler_path}")
        return
    except Exception as e:
        logger.error(f"Error loading scaler: {e}")
        return

    # --- 2. Generate Data ---
    logger.info(f"Generating {n} sequences of length {k}...")
    
    # Call the actual data generation loop
    final_df = generate_sequences(
        gp_model, scaler, k, n, 
        step_mean_ratio, step_std_ratio, 
        direction_change_factor, ranges
    )
    
    if final_df.empty:
        logger.warning("No data was generated. Check parameters and GP model.")
        return

    # --- 3. Save to Parquet ---
    try:
        # Ensure parent directory exists
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        # Save the final DataFrame to Parquet
        final_df.to_parquet(output_file, index=False)
        logger.info(f"Final processed training data saved to: {output_file}")
        logger.info(f"Data shape: {final_df.shape}")

    except Exception as e:
        logger.error(f"Failed to save data to Parquet file: {e}")

if __name__ == "__main__":
    # This block allows the script to be run as a module
    parser = argparse.ArgumentParser(description="Generate training sequences using a trained GP model.")
    
    # Inputs
    parser.add_argument('--model_path', type=str, required=True, help='Path to the saved GP model (.pkl)')
    parser.add_argument('--scaler_path', type=str, required=True, help='Path to the saved scaler (.pkl)')
    
    # Output
    parser.add_argument('--output_file', type=str, required=True, help='Path to save the final Parquet data file')
    
    # Parameters
    parser.add_argument('--k', type=int, default=10, help='Length of each sequence (default: 10)')
    parser.add_argument('--n', type=int, default=50000, help='Number of sequences to generate (default: 50000)')

    args = parser.parse_args()
    
    main(args.model_path, args.scaler_path, args.output_file, args.k, args.n)

