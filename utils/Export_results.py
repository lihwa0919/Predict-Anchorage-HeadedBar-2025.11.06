import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import os
import sys

# 상위 디렉토리를 경로에 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    EXCEL_FILE_PATH, SHEET_NAME, SKIP_ROWS,
    X_COLUMNS, Y_COLUMN, DATA_TYPE_COLUMN, USE_GPU
)
from models import Scale

#모델들 데리고 오는 경로
trained_models_path = 'outputs/trained_models'
date = '1015'
# DNN 모델 클래스 정의 (DNN_model.py와 동일)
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

# Device 설정
device = torch.device("cuda:0" if torch.cuda.is_available() and USE_GPU else "cpu")

def load_trained_models():
    """학습된 모델들을 로드하는 함수"""
    models = {}
    
    # ML 모델들 로드
    model_files = {
        'Decision_Tree': f'{trained_models_path}/decision_tree.pkl',
        'KNN': f'{trained_models_path}/knn.pkl',
        'Random_Forest': f'{trained_models_path}/random_forest.pkl',
        'XGBoost': f'{trained_models_path}/xgboost.pkl',
        'SVR': f'{trained_models_path}/svr.pkl'
    }
    
    for model_name, file_path in model_files.items():
        if os.path.exists(file_path):
            models[model_name] = joblib.load(file_path)
            print(f"✅ {model_name} 모델 로드 완료")
        else:
            print(f"❌ {model_name} 모델 파일을 찾을 수 없음: {file_path}")
    
    # DNN 모델 로드
    dnn_model_path = f'{trained_models_path}/DNN_ANN_batch_4.pt'
    if os.path.exists(dnn_model_path):
        try:
            # DNN 모델 구조 생성 (저장된 모델과 일치하도록 수정)
            input_size = len(X_COLUMNS)
            dnn_model = ANN_batch_4(input_size, 51, 14, 61, 74, 1).to(device).double()
            
            # 가중치 로드
            dnn_model.load_state_dict(torch.load(dnn_model_path, map_location=device))
            dnn_model.eval()  # 평가 모드로 설정
            
            models['DNN'] = dnn_model
            print(f"✅ DNN 모델 로드 완료")
        except Exception as e:
            print(f"❌ DNN 모델 로드 실패: {e}")
    else:
        print(f"❌ DNN 모델 파일을 찾을 수 없음: {dnn_model_path}")
    
    return models

def export_predictions_to_excel():
    """예측 결과를 엑셀 파일에 추가하여 저장하는 함수"""
    print("=== 예측 결과를 엑셀로 내보내기 시작 ===")
    
    # 1. 원본 데이터 로드
    print("\n1. 원본 엑셀 데이터 로드 중...")
    df_original = pd.read_excel(EXCEL_FILE_PATH, sheet_name=SHEET_NAME, skiprows=SKIP_ROWS, engine='openpyxl')
    print(f"원본 데이터 형태: {df_original.shape}")
    
    # 2. Scale.py에서 데이터 설정 (이미 설정되어 있다면 스킵)
    if Scale.x_scaler is None:
        print("\n2. Scale.py 데이터 설정...")
        Scale.setup_data()
    else:
        print("\n2. Scale.py 데이터가 이미 설정되어 있습니다.")
    
    # 3. 학습된 모델들 로드
    print("\n3. 학습된 모델들 로드 중...")
    models = load_trained_models()
    
    if not models:
        print("❌ 로드된 모델이 없습니다. 먼저 ML_Scale.py를 실행해주세요.")
        return
    
    # 4. 데이터 전처리 (Scale.py와 동일한 방식)
    print("\n4. 데이터 전처리 중...")
    X = df_original[X_COLUMNS].dropna()
    Y = df_original.loc[X.index, Y_COLUMN].values.reshape(-1, 1)
    
    # Y가 0인 값 제거
    non_zero_mask = (Y != 0).flatten()
    X_filtered = X[non_zero_mask]
    Y_filtered = Y[non_zero_mask]
    
    # 필터링된 인덱스 저장
    filtered_indices = X.index[non_zero_mask]
    
    # 5. 전체 데이터에 대한 예측 수행
    print("\n5. 모든 데이터에 대한 예측 수행 중...")
    
    # 스케일링
    X_scaled_tensor = Scale.x_scaler.transform(torch.tensor(X_filtered.values, dtype=torch.float64))
    X_scaled_np = X_scaled_tensor.detach().cpu().numpy()
    
    # 결과를 저장할 딕셔너리
    predictions_dict = {}
    
    for model_name, model in models.items():
        print(f"  - {model_name} 예측 중...")
        
        if model_name == 'DNN':
            # DNN 모델의 경우 PyTorch tensor로 예측
            with torch.no_grad():
                pred_scaled_tensor = model(X_scaled_tensor)
                pred_unscaled = Scale.y_scaler.inverse_transform(pred_scaled_tensor).detach().cpu().numpy().flatten()
        else:
            # ML 모델의 경우 sklearn predict 사용
            pred_scaled = model.predict(X_scaled_np)
            
            # 역스케일링 (원래 단위로 복원)
            pred_unscaled = Scale.y_scaler.inverse_transform(
                torch.tensor(pred_scaled.reshape(-1, 1), dtype=torch.float64).to(Scale.device)
            ).detach().cpu().numpy().flatten()
        
        # 결과 저장 (모든 행에 대해 NaN으로 초기화 후 예측값 할당)
        full_predictions = np.full(len(df_original), np.nan)
        full_predictions[filtered_indices] = pred_unscaled
        
        # 컬럼명 생성 (공백 제거 및 언더스코어로 대체)
        column_name = f"{model_name.replace(' ', '_')}_result"
        predictions_dict[column_name] = full_predictions
    
    # 6. 원본 데이터프레임에 예측 결과 추가
    print("\n6. 예측 결과를 데이터프레임에 추가 중...")
    df_with_predictions = df_original.copy()
    
    for column_name, predictions in predictions_dict.items():
        df_with_predictions[column_name] = predictions
        print(f"  ✅ {column_name} 컬럼 추가 완료")
    
    # 7. 결과 저장
    print("\n7. 결과를 엑셀 파일로 저장 중...")
    # 원본 파일명에서 확장자 제거하고 _with_ML 추가
    base_filename = os.path.splitext(os.path.basename(EXCEL_FILE_PATH))[0]
    output_filename = f"outputs/results/{base_filename}_with_models{date}.xlsx"

    # outputs/results 디렉토리 생성 (없으면)
    os.makedirs('outputs/results', exist_ok=True)

    df_with_predictions.to_excel(output_filename, index=False, engine='openpyxl')
    
    print(f"✅ 결과가 '{output_filename}' 파일로 저장되었습니다!")
    print(f"원본 컬럼 수: {len(df_original.columns)}")
    print(f"예측 결과 포함 컬럼 수: {len(df_with_predictions.columns)}")
    print(f"추가된 예측 컬럼들: {list(predictions_dict.keys())}")
    
    # 8. 예측 결과 통계 및 Pred/Actual 비율 출력
    print("\n8. 예측 결과 통계:")
    print("-" * 85)
    print(f"{'Model':<20} {'Min':<10} {'Max':<10} {'Mean':<10} {'Std':<10} {'Pred/Actual':<15}")
    print("-" * 85)

    # 실제값 (0이 아닌 값들만)
    actual_values = df_with_predictions[Y_COLUMN].dropna()
    actual_values_filtered = actual_values[actual_values != 0]
    actual_mean = actual_values_filtered.mean()

    for column_name in predictions_dict.keys():
        pred_values = df_with_predictions[column_name].dropna()
        if len(pred_values) > 0:
            pred_mean = pred_values.mean()
            pred_actual_ratio = pred_mean / actual_mean if actual_mean != 0 else 0
            print(f"{column_name:<20} {pred_values.min():<10.2f} {pred_values.max():<10.2f} {pred_mean:<10.2f} {pred_values.std():<10.2f} {pred_actual_ratio:<15.4f}")

    # 실제값 정보
    print(f"{'Actual_Values':<20} {actual_values_filtered.min():<10.2f} {actual_values_filtered.max():<10.2f} {actual_mean:<10.2f} {actual_values_filtered.std():<10.2f} {'1.0000':<15}")

    # 9. Pred/Actual 비율 요약
    print("\n9. Pred/Actual 평균 비율 요약:")
    print("-" * 40)
    for column_name in predictions_dict.keys():
        pred_values = df_with_predictions[column_name].dropna()
        if len(pred_values) > 0:
            pred_mean = pred_values.mean()
            pred_actual_ratio = pred_mean / actual_mean if actual_mean != 0 else 0
            print(f"{column_name:<20}: {pred_actual_ratio:.4f}")
    print(f"{'Actual_Values':<20}: 1.0000")
    
    return df_with_predictions

if __name__ == "__main__":
    result_df = export_predictions_to_excel()