import pandas as pd
import numpy as np
import os
import sys

# 상위 디렉토리를 경로에 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    EXCEL_FILE_PATH, Y_COLUMN, DATA_TYPE_COLUMN
)

# 결과 파일 경로 설정 (상대 경로로 수정)
RESULTS_FILE_PATH = 'outputs/results/make_dataset_0903_update_with_models1015.xlsx'
OUTPUT_TXT_FILE = 'outputs/results/model_metrics_results.txt'
OUTPUT_EXCEL_FILE = 'outputs/results/model_metrics_results.xlsx'

def calculate_metrics(y_true, y_pred):
    """
    성능 지표들을 계산하는 함수

    Args:
        y_true: 실제값 배열
        y_pred: 예측값 배열

    Returns:
        dict: 계산된 지표들 (Avg, R2, CoV, RMSE, MAE, MAPE)
    """
    # NaN 제거
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]

    if len(y_true_clean) == 0:
        return {
            'Avg_pred_actual': np.nan,
            'R2': np.nan,
            'CoV': np.nan,
            'RMSE': np.nan,
            'MAE': np.nan,
            'MAPE': np.nan,
            'N': 0
        }

    # 1. f_pred/f_test의 평균 (Avg)
    pred_actual_ratio = y_pred_clean / y_true_clean
    avg_pred_actual = np.mean(pred_actual_ratio)

    # 2. R2 Score (직접 계산)
    ss_res = np.sum((y_true_clean - y_pred_clean) ** 2)
    ss_tot = np.sum((y_true_clean - np.mean(y_true_clean)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan

    # 3. CoV (Coefficient of Variation) - 예측값의 변동계수
    # CoV = (표준편차 / 평균)
    cov = (np.std(pred_actual_ratio) / np.mean(pred_actual_ratio)) if np.mean(pred_actual_ratio) != 0 else np.nan

    # 4. RMSE (Root Mean Squared Error) - 직접 계산
    mse = np.mean((y_true_clean - y_pred_clean) ** 2)
    rmse = np.sqrt(mse)

    # 5. MAE (Mean Absolute Error) - 직접 계산
    mae = np.mean(np.abs(y_true_clean - y_pred_clean))

    # 6. MAPE (Mean Absolute Percentage Error)
    mape = np.mean(np.abs((y_true_clean - y_pred_clean) / y_true_clean))

    return {
        'Avg_pred_actual': avg_pred_actual,
        'R2': r2,
        'CoV': cov,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'N': len(y_true_clean)
    }

def export_metrics_to_txt():
    """
    예측 결과에 대한 성능 지표를 계산하고 .txt 파일로 저장하는 함수
    """
    print("=== 성능 지표 계산 시작 ===\n")

    # 1. 예측 결과가 포함된 엑셀 파일 로드
    print(f"1. 예측 결과 파일 로드 중: {RESULTS_FILE_PATH}")
    if not os.path.exists(RESULTS_FILE_PATH):
        print(f"❌ 파일을 찾을 수 없습니다: {RESULTS_FILE_PATH}")
        print("먼저 Export_results.py를 실행하여 예측 결과 파일을 생성해주세요.")
        return

    df = pd.read_excel(RESULTS_FILE_PATH, engine='openpyxl')
    print(f"   데이터 형태: {df.shape}")

    # 2. 예측 결과 컬럼들 찾기
    print("\n2. 예측 결과 컬럼들 찾기...")
    prediction_columns = [col for col in df.columns if '_result' in col]
    print(f"   발견된 예측 컬럼들: {prediction_columns}")

    if len(prediction_columns) == 0:
        print("❌ 예측 결과 컬럼을 찾을 수 없습니다.")
        return

    # 3. 데이터 타입 컬럼 확인 (train/valid/test 구분)
    print(f"\n3. 데이터 타입 컬럼 확인: {DATA_TYPE_COLUMN}")
    if DATA_TYPE_COLUMN not in df.columns:
        print(f"❌ 데이터 타입 컬럼을 찾을 수 없습니다: {DATA_TYPE_COLUMN}")
        return

    # 4. 실제값 가져오기
    y_actual = df[Y_COLUMN].values

    # 5. Train/Valid/Test 마스크 생성
    print("\n4. 데이터셋 분할...")

    # Y가 0이 아니고 NaN이 아닌 데이터만 사용
    valid_mask = (y_actual != 0) & (~np.isnan(y_actual))

    # train/valid/test 구분
    train_mask = df[DATA_TYPE_COLUMN].str.contains('train', case=False, na=False).values & valid_mask
    val_mask = df[DATA_TYPE_COLUMN].str.contains('val', case=False, na=False).values & valid_mask
    test_mask = df[DATA_TYPE_COLUMN].str.contains('test', case=False, na=False).values & valid_mask

    # Test = Test + Valid
    test_combined_mask = (val_mask | test_mask)

    # Total = Train + Valid + Test
    total_mask = valid_mask

    print(f"   Train 데이터 수: {np.sum(train_mask)}")
    print(f"   Valid 데이터 수: {np.sum(val_mask)}")
    print(f"   Test 데이터 수: {np.sum(test_mask)}")
    print(f"   Test (Test+Valid) 데이터 수: {np.sum(test_combined_mask)}")
    print(f"   Total 데이터 수: {np.sum(total_mask)}")

    # 6. 각 모델에 대해 성능 지표 계산
    print("\n5. 각 모델에 대한 성능 지표 계산 중...")

    results = {}

    for pred_col in prediction_columns:
        model_name = pred_col.replace('_result', '')
        print(f"\n   처리 중: {model_name}")

        y_pred = df[pred_col].values

        # Train, Test, Total 각각에 대해 지표 계산
        results[model_name] = {
            'Train': calculate_metrics(y_actual[train_mask], y_pred[train_mask]),
            'Test': calculate_metrics(y_actual[test_combined_mask], y_pred[test_combined_mask]),
            'Total': calculate_metrics(y_actual[total_mask], y_pred[total_mask])
        }

    # 7. 결과를 .txt 파일로 저장
    print(f"\n6. 결과를 .txt 파일로 저장 중: {OUTPUT_TXT_FILE}")

    with open(OUTPUT_TXT_FILE, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("모델 성능 지표 결과\n")
        f.write("=" * 100 + "\n\n")

        # 데이터셋 정보
        f.write(f"데이터셋 정보:\n")
        f.write(f"  - Train 데이터 수: {np.sum(train_mask)}\n")
        f.write(f"  - Valid 데이터 수: {np.sum(val_mask)}\n")
        f.write(f"  - Test 데이터 수: {np.sum(test_mask)}\n")
        f.write(f"  - Test (Test+Valid) 데이터 수: {np.sum(test_combined_mask)}\n")
        f.write(f"  - Total 데이터 수: {np.sum(total_mask)}\n")
        f.write("\n" + "=" * 100 + "\n\n")

        # 각 모델의 결과 출력
        for model_name, model_results in results.items():
            f.write(f"모델: {model_name}\n")
            f.write("-" * 100 + "\n")

            # 헤더
            f.write(f"{'Dataset':<15} {'N':<8} {'Avg(pred/actual)':<18} {'R2':<10} {'CoV':<10} {'RMSE':<12} {'MAE':<12} {'MAPE':<12}\n")
            f.write("-" * 100 + "\n")

            # Train, Test, Total 결과
            for dataset_name in ['Train', 'Test', 'Total']:
                metrics = model_results[dataset_name]
                f.write(f"{dataset_name:<15} {metrics['N']:<8} {metrics['Avg_pred_actual']:<18.4f} {metrics['R2']:<10.4f} "
                       f"{metrics['CoV']:<10.4f} {metrics['RMSE']:<12.4f} {metrics['MAE']:<12.4f} {metrics['MAPE']:<12.4f}\n")

            f.write("\n" + "=" * 100 + "\n\n")

    print(f"✅ 결과가 '{OUTPUT_TXT_FILE}' 파일로 저장되었습니다!")

    # 8. 콘솔에도 결과 출력
    print("\n" + "=" * 100)
    print("성능 지표 요약 (Test 데이터셋)")
    print("=" * 100)
    print(f"{'Model':<20} {'N':<8} {'Avg(pred/actual)':<18} {'R2':<10} {'CoV':<10} {'RMSE':<12} {'MAE':<12} {'MAPE':<12}")
    print("-" * 100)

    for model_name, model_results in results.items():
        metrics = model_results['Test']
        print(f"{model_name:<20} {metrics['N']:<8} {metrics['Avg_pred_actual']:<18.4f} {metrics['R2']:<10.4f} "
              f"{metrics['CoV']:<10.4f} {metrics['RMSE']:<12.4f} {metrics['MAE']:<12.4f} {metrics['MAPE']:<12.4f}")

    print("=" * 100)

    # 9. 엑셀 파일로도 저장
    print(f"\n7. 결과를 엑셀 파일로 저장 중: {OUTPUT_EXCEL_FILE}")

    # 모델명 순서 정의 (요청한 순서대로)
    model_order = ['Decision_Tree', 'Random_Forest', 'KNN', 'SVR', 'XGBoost', 'DNN']
    model_display_names = ['DT', 'RF', 'KNN', 'SVR', 'XGB', 'DNN']

    # 엑셀용 데이터 준비
    excel_data = []

    for i, model_name in enumerate(model_order):
        if model_name in results:
            train_metrics = results[model_name]['Train']
            test_metrics = results[model_name]['Test']

            row = {
                'Model': model_display_names[i],
                'Train_r2': train_metrics['R2'],
                'Train_rmse': train_metrics['RMSE'],
                'Train_mae': train_metrics['MAE'],
                'Train_mape': train_metrics['MAPE'],
                'Train_cov': train_metrics['CoV'],
                'Test_r2': test_metrics['R2'],
                'Test_rmse': test_metrics['RMSE'],
                'Test_mae': test_metrics['MAE'],
                'Test_mape': test_metrics['MAPE'],
                'Test_cov': test_metrics['CoV']
            }
            excel_data.append(row)

    # DataFrame 생성 및 엑셀 저장
    df_excel = pd.DataFrame(excel_data)
    df_excel.to_excel(OUTPUT_EXCEL_FILE, index=False, engine='openpyxl')
    print(f"✅ 엑셀 결과가 '{OUTPUT_EXCEL_FILE}' 파일로 저장되었습니다!")

    return results

if __name__ == "__main__":
    export_metrics_to_txt()
