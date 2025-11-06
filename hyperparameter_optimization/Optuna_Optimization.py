import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler, TensorDataset
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import optuna
import sys
import os

# 상위 디렉토리를 경로에 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import Scale
from config import USE_GPU
import datetime

device = torch.device("cuda:1" if torch.cuda.is_available() and USE_GPU else "cpu")

def save_results_to_file(content, filename=None):
    if filename is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"Optuna_DNN_Results_{timestamp}.txt"
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"Results saved to: {filename}")
    return filename

class ANN_batch_4(nn.Module):
    """ANN_batch_4 모델: All_Models.py와 동일한 4개의 hidden layer를 가진 신경망"""
    def __init__(self, input_size, hidden_size1, hidden_size2, hidden_size3, hidden_size4, output_size=1):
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
        # 배치 크기가 1인 경우 BatchNorm 스킵
        if x.size(0) == 1:
            x = self.relu(self.layer1(x))
            x = self.relu(self.layer2(x))
            x = self.relu(self.layer3(x))
            x = self.relu(self.layer4(x))
        else:
            x = self.relu(self.bn1(self.layer1(x)))
            x = self.relu(self.bn2(self.layer2(x)))
            x = self.relu(self.bn3(self.layer3(x)))
            x = self.relu(self.bn4(self.layer4(x)))
        x = self.layer5(x)
        return x

def objective(trial):
    hidden_size1 = trial.suggest_int('hidden_size1', 1, 100)
    hidden_size2 = trial.suggest_int('hidden_size2', 1, 100)
    hidden_size3 = trial.suggest_int('hidden_size3', 1, 100)
    hidden_size4 = trial.suggest_int('hidden_size4', 1, 100)
    lr = trial.suggest_float('lr', 1e-3, 1e-1, log=True)
    batch_size = trial.suggest_categorical('batch_size', [8, 16])
    
    # 전체 데이터셋 사용 (train + val + test)
    all_x_data = np.vstack([Scale.train_x_sc_np, Scale.val_x_sc_np, Scale.test_x_sc_np])
    all_y_data = np.vstack([Scale.train_y_sc_np, Scale.val_y_sc_np, Scale.test_y_sc_np])
    
    # 전체 데이터를 numpy에서 tensor로 변환
    X_train_tensor = torch.tensor(all_x_data, dtype=torch.float64)
    Y_train_tensor = torch.tensor(all_y_data, dtype=torch.float64)
    
    dataset = TensorDataset(X_train_tensor, Y_train_tensor)
    
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    avg_val_r2 = 0
    input_size = X_train_tensor.shape[1]
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):
        # 검증 세트가 너무 작은 경우 건너뛰기
        if len(val_idx) < batch_size:
            print(f"Skipping fold {fold} due to insufficient validation samples")
            continue
        train_subsampler = SubsetRandomSampler(train_idx)
        val_subsampler = SubsetRandomSampler(val_idx)
        
        trainloader = DataLoader(dataset, batch_size=batch_size, sampler=train_subsampler, drop_last=True)
        valloader = DataLoader(dataset, batch_size=min(batch_size, len(val_idx)), sampler=val_subsampler, drop_last=True)
        
        model = ANN_batch_4(input_size, hidden_size1, hidden_size2, hidden_size3, hidden_size4).to(device).double()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss().to(device)
        
        for epoch in range(1000):
            model.train()
            for inputs, targets in trainloader:
                optimizer.zero_grad()
                inputs = inputs.to(device)
                targets = targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward(retain_graph=True)
                optimizer.step()
            
            # 최종 검증 단계에서 R² 계산
            model.eval()
            val_predictions = []
            val_actuals = []
            with torch.no_grad():
                for inputs, targets in valloader:
                    inputs = inputs.to(device)
                    targets = targets.to(device)
                    outputs = model(inputs)
                    val_predictions.extend(outputs.cpu().numpy().ravel())
                    val_actuals.extend(targets.cpu().numpy().ravel())
            
            # R² 계산
            if len(val_predictions) > 0:
                fold_r2 = r2_score(val_actuals, val_predictions)
                avg_val_r2 += fold_r2
    
    avg_val_r2 /= 5
    return avg_val_r2

def optimize_dnn_model():
    print("=" * 80)
    print("DNN Model (ANN_batch_4) Hyperparameter Optimization with Optuna")
    print("=" * 80)
    
    print("Setting up data from Scale.py...")
    if not Scale.setup_data():
        print("Failed to setup data!")
        return
    
    # 데이터가 제대로 로드되었는지 확인
    if Scale.train_x_sc_np is None or Scale.train_y_sc_np is None:
        print("Error: Training data is None. Check Scale.py setup.")
        return
    
    # 전체 데이터셋 준비
    all_x_data = np.vstack([Scale.train_x_sc_np, Scale.val_x_sc_np, Scale.test_x_sc_np])
    all_y_data = np.vstack([Scale.train_y_sc_np, Scale.val_y_sc_np, Scale.test_y_sc_np])
    
    print(f"Full dataset shape: X={all_x_data.shape}, Y={all_y_data.shape}")
    print("Using ANN_batch_4 model (4 hidden layers) - same as All_Models.py")
    print("Applying 5-fold Cross Validation - same as GridSearchCV")
    
    # Optuna 최적화 실행
    print("\n" + "="*50)
    print("Optimizing ANN_batch_4 with Optuna...")
    print("="*50)
    
    study = optuna.create_study(direction='maximize')  # R²는 높을수록 좋음
    study.optimize(objective, n_trials=100)
    
    best_params = study.best_params
    best_r2 = study.best_value
    
    dnn_result = f"ANN_batch_4 Best Parameters: {best_params}\n"
    dnn_result += f"ANN_batch_4 Best R²: {best_r2:.6f}\n"
    print(dnn_result)
    
    # Final results summary
    print("\n" + "="*80)
    print("DNN OPTIMIZATION RESULTS SUMMARY")
    print("="*80)
    
    final_content = f"DNN Model (ANN_batch_4) Hyperparameter Optimization Results (Optuna)\n"
    final_content += f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    final_content += f"Full dataset shape: X={all_x_data.shape}, Y={all_y_data.shape}\n"
    final_content += f"Model architecture: 4 hidden layers with BatchNorm and ReLU activation\n"
    final_content += f"Optimization method: 5-Fold Cross Validation with 1000 epochs per fold\n"
    final_content += f"Number of trials: 100\n\n"
    
    final_content += dnn_result
    
    print(final_content)
    
    filename = save_results_to_file(final_content)
    
    return {
        'ann_batch_4': best_params,
        'best_r2': best_r2,
        'results_file': filename
    }

if __name__ == "__main__":
    
    results = optimize_dnn_model()