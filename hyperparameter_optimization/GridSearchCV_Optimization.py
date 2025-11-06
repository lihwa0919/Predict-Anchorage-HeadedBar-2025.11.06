import numpy as np
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV, KFold
import xgboost as xgb
import datetime
import os
import sys

# 상위 디렉토리를 경로에 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import Scale

def save_results_to_file(content, filename=None):
    if filename is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"GridSearchCV_Results_{timestamp}.txt"
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"Results saved to: {filename}")
    return filename

def optimize_ml_models():
    print("=" * 80)
    print("ML Model Hyperparameter Optimization")
    print("=" * 80)
    
    results = []
    
    print("Setting up data from Scale.py...")
    if not Scale.setup_data():
        print("Failed to setup data!")
        return
    
    # 전체 데이터셋 사용 (train + val + test)
    all_x_data = np.vstack([Scale.train_x_sc_np, Scale.val_x_sc_np, Scale.test_x_sc_np])
    all_y_data = np.vstack([Scale.train_y_sc_np, Scale.val_y_sc_np, Scale.test_y_sc_np])
    
    print(f"전체 데이터셋 shape: X={all_x_data.shape}, Y={all_y_data.shape}")
    print(f"5-fold Cross Validation 사용 (shuffle=True)")
    
    # 데이터 셔플을 위한 KFold 설정
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # 1. Support Vector Regression (SVR)
    print("\n" + "="*50)
    print("1. Optimizing SVR...")
    print("="*50)
    
    params_SVR = [
        {
            'kernel': ['linear', 'rbf', 'sigmoid'], 
            'degree': [1, 2, 3], 
            'C': [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000], 
            'epsilon': [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1], 
            'gamma': [0.01, 0.1, 1, 10, 100]
        }   
    ]
    
    svr_model = SVR()
    grid_svr = GridSearchCV(svr_model, params_SVR, cv=cv, scoring="r2", verbose=1)
    grid_svr.fit(all_x_data, all_y_data.ravel())
    
    svr_result = f"SVR Best Parameters: {grid_svr.best_params_}\n"
    svr_result += f"SVR Best Score: {grid_svr.best_score_:.6f}\n"
    print(svr_result)
    results.append(svr_result)
    
    # 2. Random Forest
    print("\n" + "="*50)
    print("2. Optimizing Random Forest...")
    print("="*50)
    
    params_RF = { 
        'n_estimators': [50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1400, 1500],
        'max_depth': list(range(2, 11, 2)),
        'max_features': ['auto', 'sqrt', 'log2']
    }
    
    rf_regressor = RandomForestRegressor(random_state=42)
    grid_rf = GridSearchCV(rf_regressor, params_RF, cv=cv, scoring="r2", verbose=1)
    grid_rf.fit(all_x_data, all_y_data.ravel())
    
    rf_result = f"Random Forest Best Parameters: {grid_rf.best_params_}\n"
    rf_result += f"Random Forest Best Score: {grid_rf.best_score_:.6f}\n"
    print(rf_result)
    results.append(rf_result)
    
    # 3. XGBoost
    print("\n" + "="*50)
    print("3. Optimizing XGBoost...")
    print("="*50)
    
    params_XGB = {
        'n_estimators': [10, 25, 50, 100, 200, 500, 1000, 1500],
        'learning_rate': [0.01, 0.02, 0.03, 0.04, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5],
        'max_depth': list(range(1, 7)),
        'objective': ['reg:squarederror']
    }
    
    XGB_model = xgb.XGBRegressor()
    grid_XGB = GridSearchCV(XGB_model, params_XGB, cv=cv, scoring="r2", verbose=1)
    grid_XGB.fit(all_x_data, all_y_data.ravel())
    
    xgb_result = f"XGBoost Best Parameters: {grid_XGB.best_params_}\n"
    xgb_result += f"XGBoost Best Score: {grid_XGB.best_score_:.6f}\n"
    print(xgb_result)
    results.append(xgb_result)
    
    # 4. K-Nearest Neighbors
    print("\n" + "="*50)
    print("4. Optimizing KNN...")
    print("="*50)
    
    params_KNN = [{
        'n_neighbors': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        'weights': ['uniform', 'distance'],
        'p': [1, 2], 
        'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute']
    }]
    
    knr = KNeighborsRegressor()
    grid_knr = GridSearchCV(knr, params_KNN, cv=cv, scoring='r2', verbose=1)
    grid_knr.fit(all_x_data, all_y_data.ravel())
    
    knn_result = f"KNN Best Parameters: {grid_knr.best_params_}\n"
    knn_result += f"KNN Best Score: {grid_knr.best_score_:.6f}\n"
    print(knn_result)
    results.append(knn_result)
    
    # 5. Decision Tree
    print("\n" + "="*50)
    print("5. Optimizing Decision Tree...")
    print("="*50)
    
    params_DT = [{
        'max_depth': np.arange(2, 21),
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 5],
        'max_features': ['auto', 'sqrt', 'log2']
    }]
    
    dtr = DecisionTreeRegressor()
    grid_DT = GridSearchCV(dtr, params_DT, cv=cv, scoring='r2', verbose=1)
    grid_DT.fit(all_x_data, all_y_data.ravel())
    
    dt_result = f"Decision Tree Best Parameters: {grid_DT.best_params_}\n"
    dt_result += f"Decision Tree Best Score: {grid_DT.best_score_:.6f}\n"
    print(dt_result)
    results.append(dt_result)
    
    # Final results summary
    print("\n" + "="*80)
    print("OPTIMIZATION RESULTS SUMMARY")
    print("="*80)
    
    final_content = f"ML Model Hyperparameter Optimization Results\n"
    final_content += f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    final_content += f"Full dataset shape: X={all_x_data.shape}, Y={all_y_data.shape}\n"
    final_content += f"5-fold Cross Validation used\n\n"
    
    for i, result in enumerate(results, 1):
        final_content += f"{i}. {result}\n"
    
    print(final_content)
    
    filename = save_results_to_file(final_content)
    
    return {
        'svr': grid_svr.best_params_,
        'random_forest': grid_rf.best_params_,
        'xgboost': grid_XGB.best_params_,
        'knn': grid_knr.best_params_,
        'decision_tree': grid_DT.best_params_,
        'results_file': filename
    }

if __name__ == "__main__":
    results = optimize_ml_models()