import json
from pathlib import Path
import numpy as np

from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import (
    train_test_split,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
RESULT_PATH = "results.json"
CV_N_JOBS = 1


def load_dataset():
    """데이터 세트를 로드하고 feature, target 데이터를 반환합니다."""
    data = load_wine()
    return data.data, data.target, list(data.target_names), list(data.feature_names)


def split_dataset(X, y):
    """학습 및 테스트 데이터로 분리합니다."""
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def build_model():
    """파이프라인 모델을 생성합니다."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])


def evaluate_cross_validation(model, X_train, y_train):
    """지정된 모델에 대해 반복 교차 검증을 수행하고 점수를 반환합니다."""
    repeated_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
    
    cv_scores = cross_val_score(
        model, X_train, y_train, cv=repeated_cv, scoring="accuracy", n_jobs=CV_N_JOBS
    )
    return cv_scores


def evaluate_oof(model, X_train, y_train, target_names):
    """OOF(Out-Of-Fold) 예측 및 평가를 수행합니다."""
    oof_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    oof_pred = cross_val_predict(
        model, X_train, y_train, cv=oof_cv, n_jobs=CV_N_JOBS
    )
    
    oof_report = classification_report(
        y_train, oof_pred, target_names=target_names, output_dict=True, zero_division=0
    )
    oof_confusion = confusion_matrix(y_train, oof_pred)
    
    return oof_report, oof_confusion


def evaluate_test_set(model, X_train, y_train, X_test, y_test, target_names):
    """최종 모델을 학습하고 테스트 데이터로 평가합니다."""
    model.fit(X_train, y_train)
    y_test_pred = model.predict(X_test)
    
    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_report = classification_report(
        y_test, y_test_pred, target_names=target_names, output_dict=True, zero_division=0
    )
    test_confusion = confusion_matrix(y_test, y_test_pred)
    
    return test_accuracy, test_report, test_confusion


def compile_results(X, X_train, X_test, feature_names, target_names, 
                    cv_scores, oof_report, oof_confusion, 
                    test_accuracy, test_report, test_confusion):
    """모든 평가 결과를 하나의 딕셔너리로 묶어 반환합니다."""
    return {
        "dataset": "Wine",
        "model_name": "LogisticRegression + StandardScaler",
        "random_state": RANDOM_STATE,
        "n_samples_total": int(len(X)),
        "n_features": int(X.shape[1]),
        "feature_names": feature_names,
        "class_names": target_names,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "cross_validation": {
            "strategy": "RepeatedStratifiedKFold",
            "n_splits": 5,
            "n_repeats": 5,
            "scoring": "accuracy",
            "scores": [float(x) for x in cv_scores],
            "mean_accuracy": float(np.mean(cv_scores)),
            "std_accuracy": float(np.std(cv_scores)),
        },
        "oof_evaluation": {
            "strategy": "StratifiedKFold",
            "n_splits": 5,
            "classification_report": oof_report,
            "confusion_matrix": oof_confusion.tolist(),
        },
        "test_evaluation": {
            "accuracy": float(test_accuracy),
            "classification_report": test_report,
            "confusion_matrix": test_confusion.tolist(),
        },
    }


def save_results(results_dict, file_path=RESULT_PATH):
    """결과 딕셔너리를 JSON 파일로 저장합니다."""
    Path(file_path).write_text(
        json.dumps(results_dict, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def train_and_evaluate():
    """전체 학습 및 평가 파이프라인을 실행합니다."""
    X, y, target_names, feature_names = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    
    model = build_model()
    
    # 평가 진행
    cv_scores = evaluate_cross_validation(model, X_train, y_train)
    oof_report, oof_confusion = evaluate_oof(model, X_train, y_train, target_names)
    test_accuracy, test_report, test_confusion = evaluate_test_set(
        model, X_train, y_train, X_test, y_test, target_names
    )
    
    # 결과 취합 및 저장
    results = compile_results(
        X, X_train, X_test, feature_names, target_names,
        cv_scores, oof_report, oof_confusion,
        test_accuracy, test_report, test_confusion
    )
    
    save_results(results)
    return results


if __name__ == "__main__":
    results = train_and_evaluate()

    print("\n=== Model Summary ===")
    print("Dataset:", results["dataset"])
    print("Model:", results["model_name"])
    print("Train size:", results["train_size"])
    print("Test size:", results["test_size"])

    print("\n=== Cross Validation ===")
    print(
        f"CV Accuracy: {results['cross_validation']['mean_accuracy']:.4f} "
        f"(± {results['cross_validation']['std_accuracy']:.4f})"
    )

    print("\n=== Test Evaluation ===")
    print(f"Test Accuracy: {results['test_evaluation']['accuracy']:.4f}")

    print(f"\n{RESULT_PATH} 파일 저장 완료")
