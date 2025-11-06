import pandas as pd
import numpy as np
import torch
import os
import random
import sys

# 상위 디렉토리를 경로에 추가 (config.py를 찾기 위해)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# config.py 설정 불러오기
try:
    from config import (
        EXCEL_FILE_PATH, SHEET_NAME, SKIP_ROWS,
        X_COLUMNS, Y_COLUMN, DATA_TYPE_COLUMN,
        RANDOM_SEED, TRAIN_RATIO, VAL_RATIO, USE_GPU
    )
    print("config.py 설정을 불러왔습니다.")
except ImportError:
    print("config.py를 찾을 수 없습니다")
    

device = torch.device("cuda:0" if torch.cuda.is_available() and USE_GPU else "cpu")

class MinMaxScaler_tn:
    def __init__(self):
        self.min_val = None
        self.max_val = None

    def fit(self, tensor_data):
        tensor_data = tensor_data.to(device)
        self.min_val = torch.min(tensor_data, dim=0).values
        self.max_val = torch.max(tensor_data, dim=0).values

    def transform(self, tensor_data):
        tensor_data = tensor_data.to(device)
        scaled_data = (tensor_data - self.min_val) / (self.max_val - self.min_val)
        return scaled_data

    def inverse_transform(self, scaled_tensor):
        scaled_tensor = scaled_tensor.to(device)
        restored_data = scaled_tensor * (self.max_val - self.min_val) + self.min_val
        return restored_data

    def print_minmax(self):
        print(self.min_val)
        print(self.max_val)


def load_excel_file():
    """config.py 설정을 사용하여 엑셀 파일을 로드하는 함수"""
    try:
        print(f"\n엑셀 파일 로드 중: {EXCEL_FILE_PATH}")
        print(f"시트: {SHEET_NAME}, Skip rows: {SKIP_ROWS}")
        
        df = pd.read_excel(EXCEL_FILE_PATH, sheet_name=SHEET_NAME, skiprows=SKIP_ROWS, engine='openpyxl')
        print(f"데이터 로드 성공! 형태: {df.shape}")
        print(f"컬럼 목록: {list(df.columns)}")
        return df
        
    except FileNotFoundError:
        print(f"파일을 찾을 수 없습니다: {EXCEL_FILE_PATH}")
        print("config.py에서 EXCEL_FILE_PATH를 확인해주세요.")
        return None
    except Exception as e:
        print(f"파일 로드 중 오류 발생: {e}")
        return None

def select_columns(df):
    """config.py 설정을 사용하여 X, Y 컬럼을 선택하는 함수"""
    print("\n=== 컬럼 선택 (config.py 설정 사용) ===")
    print(f"사용 가능한 컬럼: {list(df.columns)}")
    
    # config.py에서 설정된 컬럼들 사용
    x_columns = X_COLUMNS
    y_column = Y_COLUMN
    
    # 유효한 컬럼인지 확인
    invalid_x_cols = [col for col in x_columns if col not in df.columns]
    if invalid_x_cols:
        print(f"❌ config.py에서 설정한 X 컬럼 중 존재하지 않는 컬럼: {invalid_x_cols}")
        print(f"사용 가능한 컬럼에서 선택해주세요: {list(df.columns)}")
        return None, None
    
    if y_column not in df.columns:
        print(f"❌ config.py에서 설정한 Y 컬럼이 존재하지 않음: {y_column}")
        print(f"사용 가능한 컬럼에서 선택해주세요: {list(df.columns)}")
        return None, None
    
    print(f"\n✅ 선택된 X 컬럼들 ({len(x_columns)}개): {x_columns}")
    print(f"✅ 선택된 Y 컬럼: {y_column}")
    
    return x_columns, y_column

def check_data_type_column(df):
    """config.py 설정을 사용하여 데이터 타입 컬럼을 확인하는 함수"""
    print("\n=== 데이터 타입 컬럼 확인 (config.py 설정 사용) ===")
    
    type_column = DATA_TYPE_COLUMN
    
    if type_column is None:
        print("❌ config.py에서 DATA_TYPE_COLUMN이 None으로 설정됨. 자동 분할을 사용합니다.")
        return None
    
    if type_column not in df.columns:
        print(f"❌ config.py에서 설정한 데이터 타입 컬럼이 존재하지 않음: {type_column}")
        print(f"사용 가능한 컬럼: {list(df.columns)}")
        print("자동 분할을 사용합니다.")
        return None
    
    # 해당 컬럼의 고유값들 확인
    unique_values = df[type_column].unique()
    print(f"✅ 데이터 타입 컬럼: {type_column}")
    print(f"고유값들: {unique_values}")
    
    return type_column

# 파일을 import할 때 자동으로 실행되는 부분
def process_data():
    """메인 데이터 처리 함수"""
    # 1. 엑셀 파일 로드
    df = load_excel_file()
    
    # 2. X, Y 컬럼 선택
    x_columns, y_column = select_columns(df)
    if x_columns is None or y_column is None:
        print("컬럼 선택 실패")
        return None
    
    # 3. 데이터 타입 컬럼 확인
    type_column = check_data_type_column(df)
    
    # 4. 데이터 전처리
    X = df[x_columns].dropna()
    Y = df.loc[X.index, y_column].values.reshape(-1, 1)
    
    # Y가 0인 값 제거
    non_zero_mask = (Y != 0).flatten()
    X = X[non_zero_mask]
    Y = Y[non_zero_mask]
    
    print(f"\n전처리 후 데이터 형태 - X: {X.shape}, Y: {Y.shape}")
    
    # 5. 스케일러 생성
    x_scaler = MinMaxScaler_tn()
    y_scaler = MinMaxScaler_tn()
    
    x_scaler.fit(torch.FloatTensor(X.values))
    y_scaler.fit(torch.FloatTensor(Y))
    
    # 6. 전체 데이터 스케일링
    X_scaled = x_scaler.transform(torch.tensor(X.values, dtype=torch.float64, requires_grad=True))
    Y_scaled = y_scaler.transform(torch.tensor(Y, dtype=torch.float64, requires_grad=False))
    
    # 7. 데이터 분할
    if type_column is not None:
        # 타입 컬럼 기반 데이터 분할
        train_mask = df.loc[X.index, type_column].str.contains('train', case=False, na=False)
        val_mask = df.loc[X.index, type_column].str.contains('val', case=False, na=False)
        test_mask = df.loc[X.index, type_column].str.contains('test', case=False, na=False)
        
        # 마스크 적용 시 인덱스 재조정
        train_indices = X.index[train_mask[non_zero_mask]].tolist()
        val_indices = X.index[val_mask[non_zero_mask]].tolist()
        test_indices = X.index[test_mask[non_zero_mask]].tolist()
    else:
        # 자동 분할 (비율 기반)
        print("타입 컬럼이 없으므로 자동 분할을 사용합니다.")
        n_samples = len(X)
        indices = list(range(n_samples))
        
        # 시드 설정
        random.seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)
        random.shuffle(indices)
        
        # 분할 지점 계산
        train_end = int(n_samples * TRAIN_RATIO)
        val_end = train_end + int(n_samples * VAL_RATIO)
        
        train_indices = indices[:train_end]
        val_indices = indices[train_end:val_end]
        test_indices = indices[val_end:]
    
    # 각 데이터셋 생성
    train_x_unsc_tn = torch.tensor(X.iloc[train_indices].values, dtype=torch.float64).to(device)
    train_y_unsc_tn = torch.tensor(Y[train_indices], dtype=torch.float64).to(device)
    val_x_unsc_tn = torch.tensor(X.iloc[val_indices].values, dtype=torch.float64).to(device)
    val_y_unsc_tn = torch.tensor(Y[val_indices], dtype=torch.float64).to(device)
    test_x_unsc_tn = torch.tensor(X.iloc[test_indices].values, dtype=torch.float64).to(device)
    test_y_unsc_tn = torch.tensor(Y[test_indices], dtype=torch.float64).to(device)
    
    # 스케일된 데이터
    train_x_sc_tn = x_scaler.transform(train_x_unsc_tn)
    train_y_sc_tn = y_scaler.transform(train_y_unsc_tn)
    val_x_sc_tn = x_scaler.transform(val_x_unsc_tn)
    val_y_sc_tn = y_scaler.transform(val_y_unsc_tn)
    test_x_sc_tn = x_scaler.transform(test_x_unsc_tn)
    test_y_sc_tn = y_scaler.transform(test_y_unsc_tn)
    
    # 8. numpy 변환 (ML 모델 학습용)
    train_x_sc_np = train_x_sc_tn.detach().cpu().numpy()
    train_y_sc_np = train_y_sc_tn.detach().cpu().numpy()
    val_x_sc_np = val_x_sc_tn.detach().cpu().numpy()
    val_y_sc_np = val_y_sc_tn.detach().cpu().numpy()
    test_x_sc_np = test_x_sc_tn.detach().cpu().numpy()
    test_y_sc_np = test_y_sc_tn.detach().cpu().numpy()
    
    train_x_unsc_np = train_x_unsc_tn.detach().cpu().numpy()
    train_y_unsc_np = train_y_unsc_tn.detach().cpu().numpy()
    val_x_unsc_np = val_x_unsc_tn.detach().cpu().numpy()
    val_y_unsc_np = val_y_unsc_tn.detach().cpu().numpy()
    test_x_unsc_np = test_x_unsc_tn.detach().cpu().numpy()
    test_y_unsc_np = test_y_unsc_tn.detach().cpu().numpy()

    return {
        'x_scaler': x_scaler,
        'y_scaler': y_scaler,
        'train_x_unsc_tn': train_x_unsc_tn,
        'train_y_unsc_tn': train_y_unsc_tn,
        'val_x_unsc_tn': val_x_unsc_tn,
        'val_y_unsc_tn': val_y_unsc_tn,
        'test_x_unsc_tn': test_x_unsc_tn,
        'test_y_unsc_tn': test_y_unsc_tn,
        'train_x_sc_tn': train_x_sc_tn,
        'train_y_sc_tn': train_y_sc_tn,
        'val_x_sc_tn': val_x_sc_tn,
        'val_y_sc_tn': val_y_sc_tn,
        'test_x_sc_tn': test_x_sc_tn,
        'test_y_sc_tn': test_y_sc_tn,
        'train_x_sc_np': train_x_sc_np,
        'train_y_sc_np': train_y_sc_np,
        'val_x_sc_np': val_x_sc_np,
        'val_y_sc_np': val_y_sc_np,
        'test_x_sc_np': test_x_sc_np,
        'test_y_sc_np': test_y_sc_np,
        'train_x_unsc_np': train_x_unsc_np,
        'train_y_unsc_np': train_y_unsc_np,
        'val_x_unsc_np': val_x_unsc_np,
        'val_y_unsc_np': val_y_unsc_np,
        'test_x_unsc_np': test_x_unsc_np,
        'test_y_unsc_np': test_y_unsc_np
    }

# 변수들을 미리 초기화 (실제 데이터는 setup_data() 호출시 설정)
x_scaler = None
y_scaler = None
train_x_unsc_tn = None
train_y_unsc_tn = None
val_x_unsc_tn = None
val_y_unsc_tn = None
test_x_unsc_tn = None
test_y_unsc_tn = None
train_x_sc_tn = None
train_y_sc_tn = None
val_x_sc_tn = None
val_y_sc_tn = None
test_x_sc_tn = None
test_y_sc_tn = None
train_x_sc_np = None
train_y_sc_np = None
val_x_sc_np = None
val_y_sc_np = None
test_x_sc_np = None
test_y_sc_np = None
train_x_unsc_np = None
train_y_unsc_np = None
val_x_unsc_np = None
val_y_unsc_np = None
test_x_unsc_np = None
test_y_unsc_np = None

def setup_data():
    """데이터를 설정하는 함수 (명시적으로 호출해야 함)"""
    global x_scaler, y_scaler, train_x_unsc_tn, train_y_unsc_tn, val_x_unsc_tn, val_y_unsc_tn
    global test_x_unsc_tn, test_y_unsc_tn, train_x_sc_tn, train_y_sc_tn, val_x_sc_tn, val_y_sc_tn
    global test_x_sc_tn, test_y_sc_tn, train_x_sc_np, train_y_sc_np, val_x_sc_np, val_y_sc_np
    global test_x_sc_np, test_y_sc_np, train_x_unsc_np, train_y_unsc_np, val_x_unsc_np, val_y_unsc_np
    global test_x_unsc_np, test_y_unsc_np
    
    print("Scale.py 데이터 설정을 시작합니다...")
    data_vars = process_data()
    if data_vars:
        # 모든 변수를 글로벌로 설정
        x_scaler = data_vars['x_scaler']
        y_scaler = data_vars['y_scaler']
        train_x_unsc_tn = data_vars['train_x_unsc_tn']
        train_y_unsc_tn = data_vars['train_y_unsc_tn']
        val_x_unsc_tn = data_vars['val_x_unsc_tn']
        val_y_unsc_tn = data_vars['val_y_unsc_tn']
        test_x_unsc_tn = data_vars['test_x_unsc_tn']
        test_y_unsc_tn = data_vars['test_y_unsc_tn']
        train_x_sc_tn = data_vars['train_x_sc_tn']
        train_y_sc_tn = data_vars['train_y_sc_tn']
        val_x_sc_tn = data_vars['val_x_sc_tn']
        val_y_sc_tn = data_vars['val_y_sc_tn']
        test_x_sc_tn = data_vars['test_x_sc_tn']
        test_y_sc_tn = data_vars['test_y_sc_tn']
        train_x_sc_np = data_vars['train_x_sc_np']
        train_y_sc_np = data_vars['train_y_sc_np']
        val_x_sc_np = data_vars['val_x_sc_np']
        val_y_sc_np = data_vars['val_y_sc_np']
        test_x_sc_np = data_vars['test_x_sc_np']
        test_y_sc_np = data_vars['test_y_sc_np']
        train_x_unsc_np = data_vars['train_x_unsc_np']
        train_y_unsc_np = data_vars['train_y_unsc_np']
        val_x_unsc_np = data_vars['val_x_unsc_np']
        val_y_unsc_np = data_vars['val_y_unsc_np']
        test_x_unsc_np = data_vars['test_x_unsc_np']
        test_y_unsc_np = data_vars['test_y_unsc_np']
        
        print("모든 변수들이 설정 완료되었습니다!")
        return True
    else:
        print("데이터 처리 실패")
        return False

if __name__ == "__main__":
    process_data()