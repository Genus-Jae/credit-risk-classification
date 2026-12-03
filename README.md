# 고객 신용위험 분류 (German Credit)

금융 거래 고객의 정보로 **대출 고객이 신용위험(Bad)인지 예측**하는 분류 모델을 만들고, 모델 6종을 비교했습니다.

> 부트캠프(SK네트웍스 AI 캠프) 머신러닝 수업 실습을 바탕으로, 모델 비교·불균형 처리·튜닝을 직접 확장한 노트북입니다.

## 문제 정의
- 대출 심사에서는 **위험 고객을 놓치는 비용**(부실)이 정상 고객을 거절하는 비용보다 큽니다.
- 데이터의 정상:위험 비율이 약 7:3으로 불균형이라 정확도(Accuracy)만으로는 판단할 수 없어, **재현율(Recall)과 F1**을 함께 봤습니다.

## 데이터
- [Statlog German Credit Data (UCI)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) / [Kaggle 정리본](https://www.kaggle.com/datasets/adityapotdar23/german-credit-data)
- 고객 1,000명: 나이, 성별, 직업 숙련도, 주거 형태, 저축·당좌 계좌 잔고 수준, 대출 금액, 대출 기간, 대출 목적, 위험 여부
- 데이터 파일은 레포에 포함하지 않았습니다. 위 링크에서 받아 `data/german_credit_data.csv`로 두면 실행됩니다.

## 진행 과정
1. 결측치 처리: 저축·당좌 계좌 결측을 'Others' 범주로 분리
2. EDA: 변수별 위험 고객 비율 시각화 (계좌 잔고, 대출 기간, 대출 목적 등)
3. 전처리: 범주형 인코딩, 학습/테스트 8:2 분리, 정규화
4. 모델 비교: 로지스틱 회귀, 나이브 베이즈, SVM, 의사결정나무, 랜덤포레스트, XGBoost, 소프트보팅 앙상블
5. 불균형 처리: SMOTE 오버샘플링
6. 하이퍼파라미터 튜닝: Optuna

<p align="center"><img src="images/eda_checking_account.png" width="480"><br><sub>당좌 계좌 잔고가 적을수록(little) 위험 고객 비율이 높음</sub></p>

## 결과 (테스트셋)

| 모델 | 정확도 | 재현율 | F1 |
|---|---:|---:|---:|
| 로지스틱 회귀 | 0.730 | 0.217 | 0.325 |
| 랜덤포레스트 | 0.790 | 0.483 | 0.580 |
| XGBoost | 0.745 | 0.533 | 0.557 |
| **Optuna 튜닝 XGBoost** | 0.750 | **0.600** | **0.590** |

<p align="center"><img src="images/model_comparison.png" width="640"><br><sub>노트북의 테스트셋 결과값으로 다시 그린 비교 그래프</sub></p>

<p align="center"><img src="images/confusion_matrix_logistic.png" width="380"> <img src="images/feature_importance.png" width="420"><br><sub>(왼쪽) 로지스틱 회귀 혼동행렬: 위험 고객 60명 중 13명만 탐지 · (오른쪽) 랜덤포레스트 특성 중요도</sub></p>

- 로지스틱 회귀는 정확도 73%였지만 위험 고객을 22%밖에 잡지 못했습니다. 정확도만 보면 안 되는 이유를 수치로 확인했습니다.
- 튜닝한 XGBoost가 위험 고객 재현율을 0.60까지 올렸습니다.
- 의사결정나무와 앙상블은 학습 정확도 1.0, 테스트 0.70~0.77로 과적합을 확인했습니다.
- 랜덤포레스트 기준으로 **대출 금액, 당좌 계좌 잔고, 대출 기간, 나이** 순으로 위험 판단에 중요했습니다.
- SMOTE는 이 데이터에서는 오히려 테스트 F1이 낮아져(0.50), 오버샘플링이 항상 효과적이지 않다는 점도 확인했습니다.

## 금융 실무와의 연결
- 은행·카드사의 **신용평가(CSS)·여신 심사**와 같은 구조의 문제입니다.
- 불균형 데이터에서 재현율과 정밀도 사이의 균형을 고민한 경험은 부도 예측, 사기 탐지에도 그대로 적용됩니다.

## 사용 기술
Python, pandas, scikit-learn, XGBoost, imbalanced-learn(SMOTE), Optuna, matplotlib, seaborn
