import pandas as pd
import numpy as np
import random

def seed_everything(seed: int = 1004):
    random.seed(seed)
    np.random.seed(seed)

def make_dataset():
    seed_everything(40)
    
    # 1. 엑셀 파일 경로, skip row, sheet name 입력하기
    print("=== 엑셀 파일 정보 입력 ===")
    excel_path = input("Excel file path: ")
    skip_rows = int(input("Skip rows: "))
    sheet_name = input("Sheet name: ")
    
    # 엑셀 파일 읽기
    try:
        df = pd.read_excel(excel_path, skiprows=skip_rows, engine='openpyxl', sheet_name=sheet_name)
        print(f"데이터 로드 완료: {df.shape[0]}행 {df.shape[1]}열")
        print(f"컬럼 목록: {list(df.columns)}")
    except Exception as e:
        print(f"파일 읽기 오류: {e}")
        return
    
    # 2. 필요한 컬럼만 선택
    print("\n=== 컬럼 선택 ===")
    print("전체 컬럼 목록:")
    for i, col in enumerate(df.columns):
        print(f"{i}: {col}")
    
    print("\n컬럼 이름을 리스트 형태로 입력하세요.")
    print("예: ['No.', 'Author', 'Year', 'Test type']")
    
    while True:
        try:
            input_columns = input("Select columns: ")
            # 리스트 형태의 문자열을 실제 리스트로 변환
            selected_columns = eval(input_columns)
            
            # 입력이 리스트인지 확인
            if not isinstance(selected_columns, list):
                raise ValueError("리스트 형태로 입력해주세요.")
            
            # 모든 컬럼이 데이터프레임에 존재하는지 확인
            missing_columns = [col for col in selected_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"다음 컬럼들이 존재하지 않습니다: {missing_columns}")
            
            print(f"선택된 컬럼: {selected_columns}")
            break
            
        except (ValueError, SyntaxError, NameError) as e:
            print(f"❌ 입력 오류: {e}")
            print("올바른 형태로 입력해주세요. 예: ['No.', 'Author', 'Year']")
            continue
        except Exception as e:
            print(f"❌ 예상치 못한 오류: {e}")
            print("올바른 형태로 입력해주세요. 예: ['No.', 'Author', 'Year']")
            continue
    
    # 선택된 컬럼으로 데이터프레임 생성 및 결측치 제거
    df_selected = df[selected_columns].copy()
    df_selected = df_selected.dropna()
    print(f"결측치 제거 후: {df_selected.shape[0]}행 {df_selected.shape[1]}열")
    
    # 데이터 필터링
    print("\n=== 데이터 필터링 ===")
    filter_option = input("데이터를 필터링 하시겠습니까? (y/n): ").strip().lower()
    
    if filter_option == 'y':
        print("필터링할 컬럼을 선택하세요:")
        for i, col in enumerate(selected_columns):
            print(f"{i}: {col}")
        
        while True:
            try:
                filter_col_idx = int(input("필터링할 컬럼 값: "))
                if filter_col_idx < 0 or filter_col_idx >= len(selected_columns):
                    raise ValueError(f"존재하는 값 입력하세요")
                
                filter_column = selected_columns[filter_col_idx]
                break
            except ValueError as e:
                print(f"❌ 입력 오류: {e}")
                continue
        
        # 선택된 컬럼의 고유값 표시
        unique_values = df_selected[filter_column].unique()
        print(f"\n'{filter_column}' 컬럼의 고유값:")
        for i, val in enumerate(unique_values):
            print(f"{i}: {val}")
        
        # 필터링할 값 선택
        while True:
            try:
                filter_val_input = input("필터링할 값 (인덱스 또는 값 직접 입력): ")
                
                # 숫자인 경우 인덱스로 처리
                try:
                    val_idx = int(filter_val_input)
                    if val_idx < 0 or val_idx >= len(unique_values):
                        raise ValueError(f"0부터 {len(unique_values)-1} 사이의 숫자를 입력하세요.")
                    filter_value = unique_values[val_idx]
                except ValueError:
                    # 숫자가 아닌 경우 직접 값으로 처리
                    filter_value = filter_val_input
                    if filter_value not in unique_values:
                        raise ValueError(f"'{filter_value}'는 해당 컬럼에 존재하지 않는 값입니다.")
                
                break
            except ValueError as e:
                print(f"❌ 입력 오류: {e}")
                continue
        
        # 데이터 필터링 적용
        df_selected = df_selected[df_selected[filter_column] == filter_value].copy()
        print(f"\n필터링 완료: '{filter_column}' == '{filter_value}'")
        print(f"필터링 후: {df_selected.shape[0]}행 {df_selected.shape[1]}열")
    
    # 3. 데이터 분할 비율 입력
    print("\n=== 데이터 분할 비율 설정 ===")
    ratios = input("Train:Valid:Test ratio (e.g., 7:2:1): ")
    train_ratio, valid_ratio, test_ratio = [int(x.strip()) for x in ratios.split(':')]
    total_ratio = train_ratio + valid_ratio + test_ratio
    
    train_pct = train_ratio / total_ratio
    valid_pct = valid_ratio / total_ratio
    test_pct = test_ratio / total_ratio
    
    print(f"분할 비율: Train {train_pct:.2f}, Valid {valid_pct:.2f}, Test {test_pct:.2f}")
    
    # 4. 데이터 분할 및 '데이터 학습 유형' 컬럼 생성
    n_samples = len(df_selected)
    n_train = int(n_samples * train_pct)
    n_valid = int(n_samples * valid_pct)
    n_test = n_samples - n_train - n_valid
    
    # 인덱스 셔플
    indices = list(range(n_samples))
    random.shuffle(indices)
    
    # 분할
    train_indices = indices[:n_train]
    valid_indices = indices[n_train:n_train + n_valid]
    test_indices = indices[n_train + n_valid:]
    
    # '데이터 학습 유형' 컬럼 생성
    df_selected['train data type'] = ''
    df_selected.iloc[train_indices, df_selected.columns.get_loc('train data type')] = 'train'
    df_selected.iloc[valid_indices, df_selected.columns.get_loc('train data type')] = 'valid'
    df_selected.iloc[test_indices, df_selected.columns.get_loc('train data type')] = 'test'
    
    print(f"\n=== 분할 결과 ===")
    print(f"Train: {len(train_indices)}개")
    print(f"Valid: {len(valid_indices)}개")
    print(f"Test: {len(test_indices)}개")
    print(f"전체: {len(df_selected)}개")
    
    # 5. 결과 확인
    print(f"\n데이터 학습 유형별 개수:")
    print(df_selected['train data type'].value_counts())
    
    # 6. 엑셀 파일로 저장
    print("\n=== 파일 저장 ===")
    save_path = input("Save excel file path: ")
    
    try:
        df_selected.to_excel(save_path, index=False, sheet_name='processed_data')
        print(f"파일 저장 완료: {save_path}")
        print(f"저장된 데이터: {df_selected.shape[0]}행 {df_selected.shape[1]}열")
    except Exception as e:
        print(f"파일 저장 오류: {e}")

if __name__ == "__main__":
    make_dataset()