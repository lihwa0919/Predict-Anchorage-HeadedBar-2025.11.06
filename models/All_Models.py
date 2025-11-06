import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
import joblib
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost가 설치되지 않았습니다. XGBoost 모델은 건너뜁니다.")

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import Scale
from config import USE_GPU
import pandas as pd
random_num = 59

weight_folder_name = 'outputs/trained_models'
image_folder_name = 'outputs/results'

# 디렉토리 생성
os.makedirs(weight_folder_name, exist_ok=True)
os.makedirs(image_folder_name, exist_ok=True)


# Device 설정
device = torch.device("cuda:0" if torch.cuda.is_available() and USE_GPU else "cpu")
print(f"사용 중인 디바이스: {device}")

class ANN_batch_4(nn.Module):
    """ANN_batch_4 모델: 4개의 hidden layer를 가진 신경망"""
    def __init__(self, input_size, hidden_size1, hidden_size2, hidden_size3, hidden_size4, output_size):
        super(ANN_batch_4, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size1)
        self.bn1 = nn.BatchNorm1d(hidden_size1)
        
        self.layer2 = nn.Linear(hidden_size1, hidden_size2)
        self.bn2 = nn.BatchNorm1d(hidden_size2)
        
        self.layer3 = nn.Linear(hidden_size2, hidden_size3)
        self.bn3 = nn.BatchNorm1d(hidden_size3)
        
        self.layer4 = nn.Linear(hidden_size3, hidden_size4)
        self.bn4 = nn.BatchNorm1d(hidden_size4)
        
        self.layer5 = nn.Linear(hidden_size4, output_size)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.bn1(self.layer1(x)))
        x = self.relu(self.bn2(self.layer2(x)))
        x = self.relu(self.bn3(self.layer3(x)))
        x = self.relu(self.bn4(self.layer4(x)))
        x = self.layer5(x)
        return x

class AllModelsTrainer:
    def __init__(self):
        self.ml_models = {}
        self.dnn_model = None
        self.dnn_train_losses = []
        self.dnn_val_losses = []
        self.predictions = {}
        self.metrics = {}
        
    def train_ml_models(self):
        """모든 ML 모델을 학습시키는 함수"""
        print("=== 머신러닝 모델 학습 시작 ===\n")
        
        # Decision Tree
        print("1. Decision Tree 학습 중...")
        dt_regressor = DecisionTreeRegressor(
            random_state=random_num, 
            max_depth=10, 
            max_features='sqrt', 
            min_samples_leaf=1, 
            min_samples_split=5
        )
        dt_regressor.fit(Scale.train_x_sc_np, Scale.train_y_sc_np.ravel())
        self.ml_models['Decision Tree'] = dt_regressor
        joblib.dump(dt_regressor, weight_folder_name +'/decision_tree.pkl')
        print("Decision Tree 학습 완료!")
        
        # K-Nearest Neighbors
        print("2. KNN 학습 중...")
        knr = KNeighborsRegressor(
            algorithm='auto', 
            n_neighbors=3, 
            p=1, 
            weights='uniform' # distance -> uniform 으로 변경
        )
        knr.fit(Scale.train_x_sc_np, Scale.train_y_sc_np.ravel())
        self.ml_models['KNN'] = knr
        joblib.dump(knr,  weight_folder_name +'/knn.pkl')
        print("KNN 학습 완료!")
        
        # Random Forest
        print("3. Random Forest 학습 중...")
        rf_regressor = RandomForestRegressor(
            max_depth=10, 
            max_features='auto', 
            n_estimators=100, 
            random_state=random_num
        )
        rf_regressor.fit(Scale.train_x_sc_np, Scale.train_y_sc_np.ravel())
        self.ml_models['Random Forest'] = rf_regressor
        joblib.dump(rf_regressor,  weight_folder_name +'/random_forest.pkl')
        print("Random Forest 학습 완료!")
        
        # XGBoost (조건부)
        if HAS_XGB:
            print("4. XGBoost 학습 중...")
            xgb_model = xgb.XGBRegressor(
                random_state=random_num, 
                learning_rate=0.5, 
                max_depth=1, 
                n_estimators=1500, 
                objective='reg:squarederror'
            )
            xgb_model.fit(Scale.train_x_sc_np, Scale.train_y_sc_np.ravel())
            self.ml_models['XGBoost'] = xgb_model
            joblib.dump(xgb_model,  weight_folder_name +'/xgboost.pkl')
            print("XGBoost 학습 완료!")
        
        # SVR
        print("5. SVR 학습 중...")
        svr_model = SVR(
            C=5000, 
            degree=1, 
            gamma=0.01, 
            kernel='rbf', 
            epsilon=0.01
        )
        svr_model.fit(Scale.train_x_sc_np, Scale.train_y_sc_np.ravel())
        self.ml_models['SVR'] = svr_model
        joblib.dump(svr_model,  weight_folder_name +'/svr.pkl')
        print("SVR 학습 완료!")
        
        print("\n=== 모든 ML 모델 학습 완료! ===\n")
    
    def train_dnn_model(self, epochs=1000, batch_size=16):
        """DNN 모델 학습"""
        print("=== DNN 모델 학습 시작 ===")
        
        # 재현 가능하도록 시드 고정
        random_number = random_num
        torch.manual_seed(random_number)
        np.random.seed(random_number)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(random_number)
            torch.cuda.manual_seed_all(random_number)
        
        # DataLoader 생성
        train_dataset = TensorDataset(Scale.train_x_sc_tn, Scale.train_y_sc_tn)
        val_dataset = TensorDataset(Scale.test_x_sc_tn, Scale.test_y_sc_tn)
        
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_dataloader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        
        # 모델 생성
        input_size = Scale.train_x_sc_tn.shape[1]
        self.dnn_model = ANN_batch_4(input_size, 51, 14, 61, 74, 1).to(device).double()
        
        # 손실함수와 옵티마이저 설정
        criterion = nn.MSELoss().to(device)
        optimizer = optim.Adam(self.dnn_model.parameters(), lr=0.012546134781248865)
        
        # 학습 기록을 위한 변수
        self.dnn_train_losses = []
        self.dnn_val_losses = []
        best_val_loss = float('inf')
        best_model_wts = None
        best_epoch = -1
        
        print(f"모델 구조: {input_size} -> 51 -> 14 -> 61 -> 74 -> 1")
        print(f"총 에포크: {epochs}, 배치 크기: {batch_size}")
        
        for epoch in range(epochs + 1):
            # 학습 단계
            self.dnn_model.train()
            train_loss = 0
            
            for batch_data in train_dataloader:
                optimizer.zero_grad()
                
                x, y = batch_data
                x = x.to(device)
                y = y.to(device)
                
                predictions = self.dnn_model(x)
                loss = criterion(predictions, y)
                
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # 검증 단계
            self.dnn_model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_data in val_dataloader:
                    x, y = batch_data
                    x = x.to(device)
                    y = y.to(device)
                    
                    predictions = self.dnn_model(x)
                    loss = criterion(predictions, y)
                    
                    val_loss += loss.item()
            
            # 평균 손실 계산
            avg_train_loss = train_loss / len(train_dataloader)
            avg_val_loss = val_loss / len(val_dataloader)
            
            self.dnn_train_losses.append(avg_train_loss)
            self.dnn_val_losses.append(avg_val_loss)
            
            # 진행상황 출력
            if epoch % 200 == 0:
                print(f"Epoch: {epoch:4d}/{epochs} - Train Loss: {avg_train_loss:.6f} - Val Loss: {avg_val_loss:.6f}")
            
            # 최고 성능 모델 저장
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_wts = self.dnn_model.state_dict().copy()
                best_epoch = epoch
        
        # 최고 성능 모델 가중치 로드
        self.dnn_model.load_state_dict(best_model_wts)
        
        print(f"DNN 학습 완료! 최고 성능: Epoch {best_epoch}, Val Loss: {best_val_loss:.6f}")
        
        # 모델 가중치 저장
        torch.save(best_model_wts,  weight_folder_name +'/DNN_ANN_batch_4.pt')
        print("✅ DNN 모델 가중치 저장 완료!")
    
    def evaluate_all_models(self):
        """모든 모델을 평가하는 함수"""
        print("\n=== 모든 모델 평가 시작 ===\n")
        
        # ML 모델들 평가
        for model_name, model in self.ml_models.items():
            print(f"--- {model_name} 평가 ---")
            
            # 예측
            train_pred = model.predict(Scale.train_x_sc_np)
            val_pred = model.predict(Scale.val_x_sc_np)
            test_pred = model.predict(Scale.test_x_sc_np)
            
            # val+test 데이터 합쳐서 예측 (최종 test 평가용)
            val_test_x_combined = np.vstack([Scale.val_x_sc_np, Scale.test_x_sc_np])
            val_test_pred_combined = model.predict(val_test_x_combined)
            
            # 스케일 역변환 (예측값을 원래 스케일로)
            train_pred_unsc = Scale.y_scaler.inverse_transform(
                torch.tensor(train_pred.reshape(-1, 1), dtype=torch.float64).to(device)
            ).detach().cpu().numpy().ravel()
            val_pred_unsc = Scale.y_scaler.inverse_transform(
                torch.tensor(val_pred.reshape(-1, 1), dtype=torch.float64).to(device)
            ).detach().cpu().numpy().ravel()
            test_pred_unsc = Scale.y_scaler.inverse_transform(
                torch.tensor(val_test_pred_combined.reshape(-1, 1), dtype=torch.float64).to(device)
            ).detach().cpu().numpy().ravel()
            
            # 실제값 (언스케일드)
            train_actual = Scale.train_y_unsc_np.ravel()
            val_actual = Scale.val_y_unsc_np.ravel()
            test_actual = np.concatenate([Scale.val_y_unsc_np.ravel(), Scale.test_y_unsc_np.ravel()])
            
            # 메트릭 계산
            train_metrics = self.calculate_metrics(train_actual, train_pred_unsc)
            val_metrics = self.calculate_metrics(val_actual, val_pred_unsc)
            test_metrics = self.calculate_metrics(test_actual, test_pred_unsc)
            
            # 결과 저장
            self.predictions[model_name] = {
                'train': {'actual': train_actual, 'predicted': train_pred_unsc},
                'val': {'actual': val_actual, 'predicted': val_pred_unsc},
                'test': {'actual': test_actual, 'predicted': test_pred_unsc}
            }
            
            self.metrics[model_name] = {
                'train': train_metrics,
                'val': val_metrics,
                'test': test_metrics
            }
            
            # 결과 출력
            print(f"Train - RMSE: {train_metrics['rmse']:.4f}, R²: {train_metrics['r2']:.4f}, MAE: {train_metrics['mae']:.4f}, MAPE: {train_metrics['mape']:.4f}%, COV: {train_metrics['cov']:.4f}%")
            print(f"Val   - RMSE: {val_metrics['rmse']:.4f}, R²: {val_metrics['r2']:.4f}, MAE: {val_metrics['mae']:.4f}, MAPE: {val_metrics['mape']:.4f}%, COV: {val_metrics['cov']:.4f}%")
            print(f"Test  - RMSE: {test_metrics['rmse']:.4f}, R²: {test_metrics['r2']:.4f}, MAE: {test_metrics['mae']:.4f}, MAPE: {test_metrics['mape']:.4f}%, COV: {test_metrics['cov']:.4f}%")
            print()
        
        # DNN 모델 평가
        if self.dnn_model is not None:
            print("--- DNN 평가 ---")
            
            self.dnn_model.eval()
            with torch.no_grad():
                # 예측
                train_pred = self.dnn_model(Scale.train_x_sc_tn)
                val_pred = self.dnn_model(Scale.val_x_sc_tn)
                test_pred = self.dnn_model(Scale.test_x_sc_tn)
                
                # val+test 데이터 합쳐서 예측 (최종 test 평가용)
                val_test_x_combined = torch.cat([Scale.val_x_sc_tn, Scale.test_x_sc_tn], dim=0)
                val_test_pred_combined = self.dnn_model(val_test_x_combined)
                
                # 역스케일링
                train_pred_unsc = Scale.y_scaler.inverse_transform(train_pred).detach().cpu().numpy().ravel()
                val_pred_unsc = Scale.y_scaler.inverse_transform(val_pred).detach().cpu().numpy().ravel()
                test_pred_unsc = Scale.y_scaler.inverse_transform(val_test_pred_combined).detach().cpu().numpy().ravel()
                
                # 실제값
                train_actual = Scale.train_y_unsc_np.ravel()
                val_actual = Scale.val_y_unsc_np.ravel()
                test_actual = np.concatenate([Scale.val_y_unsc_np.ravel(), Scale.test_y_unsc_np.ravel()])
                
                # 메트릭 계산
                train_metrics = self.calculate_metrics(train_actual, train_pred_unsc)
                val_metrics = self.calculate_metrics(val_actual, val_pred_unsc)
                test_metrics = self.calculate_metrics(test_actual, test_pred_unsc)
                
                # 결과 저장
                self.predictions['DNN'] = {
                    'train': {'actual': train_actual, 'predicted': train_pred_unsc},
                    'val': {'actual': val_actual, 'predicted': val_pred_unsc},
                    'test': {'actual': test_actual, 'predicted': test_pred_unsc}
                }
                
                self.metrics['DNN'] = {
                    'train': train_metrics,
                    'val': val_metrics,
                    'test': test_metrics
                }
                
                # 결과 출력
                print(f"Train - RMSE: {train_metrics['rmse']:.4f}, R²: {train_metrics['r2']:.4f}, MAE: {train_metrics['mae']:.4f}, MAPE: {train_metrics['mape']:.4f}%, COV: {train_metrics['cov']:.4f}%")
                print(f"Val   - RMSE: {val_metrics['rmse']:.4f}, R²: {val_metrics['r2']:.4f}, MAE: {val_metrics['mae']:.4f}, MAPE: {val_metrics['mape']:.4f}%, COV: {val_metrics['cov']:.4f}%")
                print(f"Test  - RMSE: {test_metrics['rmse']:.4f}, R²: {test_metrics['r2']:.4f}, MAE: {test_metrics['mae']:.4f}, MAPE: {test_metrics['mape']:.4f}%, COV: {test_metrics['cov']:.4f}%")
                print()
    
    def calculate_metrics(self, actual, predicted):
        """메트릭을 계산하는 함수"""
        mse = mean_squared_error(actual, predicted)
        rmse = np.sqrt(mse)
        r2 = r2_score(actual, predicted)
        mae = mean_absolute_error(actual, predicted)

        # MAPE (Mean Absolute Percentage Error) 계산
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100

        # COV (Coefficient of Variation) 계산
        mean_actual = np.mean(actual)
        std_error = np.sqrt(mse)
        cov = (std_error / mean_actual) * 100 if mean_actual != 0 else 0

        return {
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'mae': mae,
            'mape': mape,
            'cov': cov
        }
    
    def plot_results(self):
        """결과를 시각화하는 함수"""
        print("=== 결과 시각화 생성 중 ===\n")
        
        # 1. DNN 학습 손실 그래프
        if len(self.dnn_train_losses) > 0:
            self.plot_dnn_training_loss()
        
        # 2. 모델별 성능 비교 그래프 (DNN 포함)
        self.plot_all_models_comparison()
        
        # 3. 각 모델별 예측 vs 실제 그래프
        for model_name in list(self.ml_models.keys()) + ['DNN']:
            if model_name in self.predictions:
                self.plot_model_predictions(model_name)
        
        # 4. 모든 모델의 테스트 결과 한 번에 비교
        self.plot_all_models_test()
        
        print("모든 시각화 완료!")
    
    def plot_dnn_training_loss(self):
        """DNN 학습 손실 그래프"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.dnn_train_losses, label='Train Loss', alpha=0.7)
        plt.plot(self.dnn_val_losses, label='Validation Loss', alpha=0.7)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('DNN Training and Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig( image_folder_name +'/DNN_training_loss.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_all_models_comparison(self):
        """모든 모델 성능 비교 막대그래프 (DNN 포함)"""
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        metrics = ['rmse', 'r2', 'mae']
        metric_names = ['RMSE', 'R²', 'MAE']
        
        for idx, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
            model_names = list(self.predictions.keys())
            train_values = [self.metrics[name]['train'][metric] for name in model_names]
            val_values = [self.metrics[name]['val'][metric] for name in model_names]
            test_values = [self.metrics[name]['test'][metric] for name in model_names]
            
            x = np.arange(len(model_names))
            width = 0.25
            
            axes[idx].bar(x - width, train_values, width, label='Train', alpha=0.8)
            axes[idx].bar(x, val_values, width, label='Validation', alpha=0.8)
            axes[idx].bar(x + width, test_values, width, label='Test', alpha=0.8)
            
            axes[idx].set_xlabel('Models')
            axes[idx].set_ylabel(metric_name)
            axes[idx].set_title(f'All Models Comparison - {metric_name}')
            axes[idx].set_xticks(x)
            axes[idx].set_xticklabels(model_names, rotation=45)
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(image_folder_name +'/all_models_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_model_predictions(self, model_name):
        """특정 모델의 예측 vs 실제 그래프"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        datasets = ['train', 'val', 'test']
        colors = ['blue', 'green', 'red']
        
        for idx, (dataset, color) in enumerate(zip(datasets, colors)):
            actual = self.predictions[model_name][dataset]['actual']
            predicted = self.predictions[model_name][dataset]['predicted']
            
            axes[idx].scatter(actual, predicted, alpha=0.6, color=color)
            
            # 완벽한 예측선 (y=x)
            min_val = min(min(actual), min(predicted))
            max_val = max(max(actual), max(predicted))
            axes[idx].plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8)
            
            axes[idx].set_xlabel('Actual Values')
            axes[idx].set_ylabel('Predicted Values')
            axes[idx].set_title(f'{model_name} - {dataset.capitalize()}')
            
            # R² 값 표시
            r2 = self.metrics[model_name][dataset]['r2']
            axes[idx].text(0.05, 0.95, f'R² = {r2:.4f}', transform=axes[idx].transAxes, 
                          bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8))
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(image_folder_name +f'/{model_name.replace(" ", "_")}_predictions.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_all_models_test(self):
        """모든 모델의 테스트 결과 한 번에 비교 (DNN 포함)"""
        model_names = list(self.predictions.keys())
        num_models = len(model_names)
        
        # 그리드 크기 계산
        cols = 3
        rows = (num_models + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(18, 6*rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()
        
        colors = ['blue', 'green', 'red', 'orange', 'purple', 'brown']
        
        for idx, model_name in enumerate(model_names):
            color = colors[idx % len(colors)]
            actual = self.predictions[model_name]['test']['actual']
            predicted = self.predictions[model_name]['test']['predicted']
            
            axes[idx].scatter(actual, predicted, alpha=0.6, color=color)
            
            # 완벽한 예측선
            min_val = min(min(actual), min(predicted))
            max_val = max(max(actual), max(predicted))
            axes[idx].plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8)
            
            axes[idx].set_xlabel('Actual Values')
            axes[idx].set_ylabel('Predicted Values')
            axes[idx].set_title(f'{model_name} - Test Results')
            
            # 메트릭 표시
            r2 = self.metrics[model_name]['test']['r2']
            rmse = self.metrics[model_name]['test']['rmse']
            axes[idx].text(0.05, 0.95, f'R² = {r2:.4f}\\nRMSE = {rmse:.4f}', 
                          transform=axes[idx].transAxes,
                          bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8))
            axes[idx].grid(True, alpha=0.3)
        
        # 사용하지 않는 서브플롯 제거
        for idx in range(num_models, len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        plt.savefig(image_folder_name +'/all_models_test_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_summary(self):
        """결과 요약 출력"""
        print("=== 최종 결과 요약 ===")
        print("\\n테스트 데이터 기준 성능:")
        print("-" * 90)
        print(f"{'Model':<15} {'RMSE':<10} {'R²':<10} {'MAE':<10} {'MAPE (%)':<12} {'COV (%)':<10}")
        print("-" * 90)

        # 모든 모델 결과 출력
        for model_name in self.predictions.keys():
            test_metrics = self.metrics[model_name]['test']
            print(f"{model_name:<15} {test_metrics['rmse']:<10.4f} {test_metrics['r2']:<10.4f} {test_metrics['mae']:<10.4f} {test_metrics['mape']:<12.4f} {test_metrics['cov']:<10.4f}")
        
        # 최고 성능 모델 찾기
        all_models = list(self.predictions.keys())
        best_r2_model = max(all_models, key=lambda x: self.metrics[x]['test']['r2'])
        best_rmse_model = min(all_models, key=lambda x: self.metrics[x]['test']['rmse'])
        
        print("-" * 90)
        print(f"최고 R² 모델: {best_r2_model} (R² = {self.metrics[best_r2_model]['test']['r2']:.4f})")
        print(f"최저 RMSE 모델: {best_rmse_model} (RMSE = {self.metrics[best_rmse_model]['test']['rmse']:.4f})")

    def save_results_to_excel(self):
        """모든 결과를 엑셀 파일로 저장하는 함수"""
        print("\n=== 결과를 엑셀 파일로 저장 중 ===")

        # Train_models2 폴더에 엑셀 파일 저장
        excel_path = os.path.join(weight_folder_name, 'model_comparison_results.xlsx')

        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # 1. 메트릭 비교 시트 (전치된 형태)
            metrics_data = {}
            model_names = list(self.predictions.keys())

            # 각 데이터셋별로 모든 메트릭 수집
            for dataset_type in ['train', 'test']:
                for metric in ['rmse', 'r2', 'mae', 'mape', 'cov']:
                    row_name = f"{dataset_type.capitalize()}_{metric.upper()}"
                    if metric == 'mape' or metric == 'cov':
                        row_name = f"{dataset_type.capitalize()}_{metric.upper()} (%)"

                    metrics_data[row_name] = []
                    for model_name in model_names:
                        metrics_data[row_name].append(self.metrics[model_name][dataset_type][metric])

                # Pred/Actual 평균 비율 추가
                pred_actual_ratios = []
                for model_name in model_names:
                    actual_mean = np.mean(self.predictions[model_name][dataset_type]['actual'])
                    pred_mean = np.mean(self.predictions[model_name][dataset_type]['predicted'])
                    ratio = pred_mean / actual_mean if actual_mean != 0 else 0
                    pred_actual_ratios.append(ratio)

                metrics_data[f"{dataset_type.capitalize()}_Pred/Actual"] = pred_actual_ratios

            # 데이터프레임 생성 (메트릭이 행, 모델이 열)
            df_metrics = pd.DataFrame(metrics_data, index=model_names).T
            df_metrics.index.name = 'Metric'

            # 메트릭 비교 시트 저장
            df_metrics.to_excel(writer, sheet_name='Metrics Comparison')

            # 2. 기존 형태의 모델 비교 시트도 유지
            results_data = []
            for model_name in self.predictions.keys():
                for dataset_type in ['train', 'test']:
                    metrics = self.metrics[model_name][dataset_type]

                    # Pred/Actual 비율 계산
                    actual_mean = np.mean(self.predictions[model_name][dataset_type]['actual'])
                    pred_mean = np.mean(self.predictions[model_name][dataset_type]['predicted'])
                    pred_actual_ratio = pred_mean / actual_mean if actual_mean != 0 else 0

                    row = {
                        'Model': model_name,
                        'Dataset': dataset_type.capitalize(),
                        'RMSE': metrics['rmse'],
                        'R²': metrics['r2'],
                        'MAE': metrics['mae'],
                        'MAPE (%)': metrics['mape'],
                        'COV (%)': metrics['cov'],
                        'Pred/Actual': pred_actual_ratio
                    }
                    results_data.append(row)

            df_original = pd.DataFrame(results_data)
            model_order = list(self.predictions.keys())
            df_original['Model_Order'] = df_original['Model'].apply(lambda x: model_order.index(x))
            df_original = df_original.sort_values(['Model_Order', 'Dataset'])
            df_original = df_original.drop('Model_Order', axis=1)
            df_original.to_excel(writer, sheet_name='Model Comparison', index=False)

            # 3. 각 모델별 상세 결과 시트
            for model_name in self.predictions.keys():
                model_results = []

                for dataset_type in ['train', 'test']:
                    actual = self.predictions[model_name][dataset_type]['actual']
                    predicted = self.predictions[model_name][dataset_type]['predicted']

                    for i in range(len(actual)):
                        row = {
                            'Dataset': dataset_type.capitalize(),
                            'Index': i + 1,
                            'Actual': actual[i],
                            'Predicted': predicted[i],
                            'Error': actual[i] - predicted[i],
                            'Absolute_Error': abs(actual[i] - predicted[i]),
                            'Percentage_Error': abs((actual[i] - predicted[i]) / actual[i] * 100) if actual[i] != 0 else 0
                        }
                        model_results.append(row)

                model_df = pd.DataFrame(model_results)
                sheet_name = model_name.replace(' ', '_')[:30]
                model_df.to_excel(writer, sheet_name=sheet_name, index=False)

        print(f"✅ 엑셀 파일 저장 완료: {excel_path}")
        print("- Metrics Comparison: 메트릭별 모델 비교 (전치된 형태)")
        print("- Model Comparison: 기존 형태의 모델별 결과")
        print("- 각 모델별 상세 시트: 개별 예측값과 실제값")
        return excel_path

def main():
    """메인 실행 함수"""
    print("=== 통합 모델 학습을 시작합니다 ===")
    print("먼저 Scale.py에서 데이터를 설정합니다...")
    
    # Scale.py에서 데이터 설정
    if Scale.x_scaler is None:
        print("Scale.py 데이터 설정 중...")
        if not Scale.setup_data():
            print("❌ 데이터 설정 실패!")
            print("config.py 파일의 설정을 확인해주세요.")
            return
    else:
        print("Scale.py 데이터가 이미 설정되어 있습니다.")
    
    print("✅ 데이터 설정 완료!")
    
    # 통합 트레이너 생성
    trainer = AllModelsTrainer()
    
    # ML 모델들 학습
    trainer.train_ml_models()
    
    # DNN 모델 학습
    trainer.train_dnn_model(epochs=1000, batch_size=16)
    
    # 모든 모델 평가
    trainer.evaluate_all_models()
    
    # 결과 시각화
    trainer.plot_results()
    
    # 결과 요약
    trainer.print_summary()

    # 엑셀 파일로 결과 저장
    trainer.save_results_to_excel()

    print("\n🎉 모든 모델 학습 및 평가가 완료되었습니다!")

if __name__ == "__main__":
    main()