# (GP_train.py의 리팩토링 버전)
import pandas as pd
import numpy as np
import os
import GPy
import pickle
import argparse
import logging  # <-- [FIX 1] 'import logging' 추가
from sklearn.preprocessing import StandardScaler
# ...

try:
    from inductive_taxel_modeling.utils import setup_logger
except ImportError:
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
    from inductive_taxel_modeling.utils import setup_logger

def main(input_interim_file, output_model_path, output_scaler_path):
    """
    Loads combined data, trains a GP, and saves the model and scaler.
    """
    logger = logging.getLogger("inductive-taxel-modeling") # <-- 이제 'logging'이 정의됨
    
    try:
        data = pd.read_parquet(input_interim_file)
    except FileNotFoundError:
        logger.error(f"Error: The file '{input_interim_file}' was not found.")
        return
    logger.info(f"Loaded interim data from '{input_interim_file}'")

    if 'th' in data.columns:
        data = data.rename(columns={'th': 'theta'})

    X = data[['x', 'y', 'z', 'theta']].values
    Y = data[['L']].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    logger.info("Input data (X) scaled.")

    kernel = GPy.kern.RBF(input_dim=X_scaled.shape[1], ARD=True) + GPy.kern.Bias(input_dim=X_scaled.shape[1]) # GPy.kern.Bias 수정
    gp_model = GPy.models.GPRegression(X_scaled, Y, kernel, normalizer=False)
    
    logger.info("Optimizing GP model...")
    gp_model.optimize(messages=True)
    logger.info("GP model optimization complete.")
    
    # Save Model and Scaler
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    with open(output_model_path, 'wb') as f:
        pickle.dump(gp_model, f)
    logger.info(f"GP model saved to: {output_model_path}")
    
    os.makedirs(os.path.dirname(output_scaler_path), exist_ok=True)
    with open(output_scaler_path, 'wb') as f:
        pickle.dump(scaler, f) # joblib.dump(scaler, f) 도 좋습니다.
    logger.info(f"GP scaler saved to: {output_scaler_path}")


if __name__ == '__main__':
    # python -m inductive-taxel-modeling.data.build_gp_model
    
    setup_logger() # <-- [FIX 2] 로거 설정 함수 호출
    
    parser = argparse.ArgumentParser(description="Train GP model on combined data.")
    parser.add_argument('--input_file', type=str, default="data/interim/4d_data_combined.parquet")
    parser.add_argument('--output_model', type=str, default="models/gp_model.pkl")
    parser.add_argument('--output_scaler', type=str, default="models/gp_scaler.joblib") # joblib 선호
    args = parser.parse_args()
    
    main(args.input_file, args.output_model, args.output_scaler)

