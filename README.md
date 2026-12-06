광운그룹 하계인턴 가상회사 프로그램 : 통신사 고객 이탈 예측과 유지 전략

"광운그룹 하계인턴 가상회사 프로그램"에서 진행한 프로젝트예요. 머신러닝으로 고객 이탈을 예측하고 XAI(Explainable AI)로 결과를 해석해서, 비즈니스 의사결정에 쓸 수 있는 데이터 파이프라인을 만들었습니다.

1. 프로젝트 배경과 목적 (Context)
- 소속: 광운그룹 하계인턴 가상회사 프로그램 (KW - Corporation)
- 목표: 통신 서비스 고객 데이터를 분석해서 이탈 위험이 높은 고객을 미리 찾고, 이탈에 영향을 주는 요인을 파악하는 게 목표였어요. 이걸 바탕으로 고객 관리 비용을 아낄 수 있는 전략까지 내 보려고 했습니다.

2. 분석 과정 (Technical Workflow)
- 데이터 전처리 및 탐색 (Cleaning & EDA)
  > 결측치 처리: TotalCharges 같은 수치형 열에 들어 있던 공백 문자를 처리하고 타입을 맞췄어요.
  > 특성 공학: 범주형 변수를 인코딩해서 학습용 데이터셋을 만들었습니다 (Label Encoding, One-Hot Encoding).

<img width="1168" height="768" alt="Monthly Charges Distribution by Churn" src="https://github.com/user-attachments/assets/5f96fb3e-8cc4-4921-926c-a08b1fffbc7f" />
<img width="700" height="400" alt="plot_2025-07-11 16-59-05_15" src="https://github.com/user-attachments/assets/541e9fac-ebd2-4a08-a3a6-ff80b000f2db" />
<img width="1368" height="767" alt="Customer Churn by Contract Type" src="https://github.com/user-attachments/assets/f426fad9-4e42-447b-bbaa-20bfa8358f85" />

- 모델링과 평가 (Modeling & Evaluation)
  > 다중 모델 비교: XGBoost, Gradient Boosting, Random Forest, ANN, SVM, KNN, Logistic Regression까지 7종 모델의 성능을 비교했어요.
  > 튜닝: 일반화 성능을 챙기려고 GridSearchCV로 하이퍼파라미터를 튜닝했습니다.
  > 평가 지표: Accuracy만 보지 않고, 비즈니스 관점에서 중요한 Recall(재현율)과 ROC-AUC를 위주로 봤어요.

<img width="1200" height="800" alt="roc_curve_comparison" src="https://github.com/user-attachments/assets/c98a5b34-82fc-4494-a6e7-fe9d7eaa29a6" />
<img width="1200" height="600" alt="model_comparison_metrics" src="https://github.com/user-attachments/assets/478e7042-f24c-4065-afc8-dbebfe7f8055" />


- 모델 해석 (XAI & PDP)
  > SHAP (Summary & Force Plot): 변수마다 개별 고객의 이탈 예측에 얼마나 기여하는지 시각화했어요. '블랙박스' 모델을 조금이라도 해석해 보려는 거였습니다.
  > PDP (Partial Dependence Plots): 가입 기간(tenure)과 월 요금(MonthlyCharges)이 바뀔 때 이탈 확률이 어떻게 변하는지 봤고, 비선형 관계를 확인했어요.

<img width="2367" height="2817" alt="shap_summary" src="https://github.com/user-attachments/assets/511807dc-9ec7-408d-a86f-85532bf29d19" />

3. 분석 결과 (Key Insights)
- 계약 형태: 'Month-to-Month' 계약이 이탈과 가장 강하게 연결된 지표였어요. 그래서 장기 계약으로 바꾸게 하는 프로모션이 필요하다고 봤습니다.
- 요금 임계점: 월 평균 요금이 특정 구간을 넘으면 이탈 확률이 급증하는 경향이 PDP에서 보였어요.
- 기술 지원: 온라인 보안이나 기술 지원 서비스를 안 쓰는 고객에서 이탈 징후가 뚜렷하더라구요.

4. 저장소 구성 (File Structure)
- Test_Result.py: 7종 머신러닝 모델 성능 비교, ROC 커브 시각화
- Churn_Result.py: XGBoost 기반 SHAP 분석, PDP 시각화 스크립트
- Telco_Customer_Churn.py: 데이터 전처리, 하이퍼파라미터 튜닝 (GridSearch CV)
- Telco_Churn_Visualization.py: EDA, 주요 변수별 이탈 분포 시각화
- Telco_Customer_Churn.R: R로 한 기초 통계와 데이터 탐색

5. 비즈니스에 쓴다면
- 타겟 마케팅: 데이터를 근거로 타겟 마케팅을 하면 마케팅 비용을 더 아껴 쓸 수 있을 것 같아요.
- 고객 유지: 이탈 징후를 일찍 잡아서 먼저 대응하는 체계를 만들자는 제안입니다. 이탈률 5.0%p 저감은 제안 목표이고, 달성한 결과는 아니에요.

6. 결과 재현 (Reproducibility)

이력서와 포트폴리오에 쓰는 수치는 아래 스크립트가 출력한 값이에요.

```bash
pip install -r requirements.txt
python reproduce.py
```

`reproduce.py`는 EDA 지표와 모형 성능을 한 번에 다시 계산해서 `outputs/`에 CSV로 저장합니다.

표본이 둘로 나뉘어 있어서 섞어 쓰지 않아요.

- EDA 7,043행: 원자료 전체예요. 계약 유형별·가입기간별 이탈률은 이 표본 기준입니다.
- 모델링 7,032행: TotalCharges가 공백인 11행을 뺀 학습 표본이에요.

7개 모형 비교 (70:30 분할, random_state=42, StandardScaler 적용, 테스트셋 기준)

| 모형 | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Gradient Boosting | 0.8000 | 0.6534 | 0.5276 | 0.5838 | **0.8414** |
| Logistic Regression | 0.7948 | 0.6356 | 0.5348 | 0.5808 | 0.8392 |
| Random Forest | 0.7853 | 0.6222 | 0.4902 | 0.5484 | 0.8161 |
| XGBoost | 0.7697 | 0.5773 | 0.4991 | 0.5354 | 0.8076 |
| ANN | 0.7815 | 0.6190 | 0.4635 | 0.5301 | 0.8025 |
| SVM | 0.7896 | 0.6396 | 0.4777 | 0.5469 | 0.8000 |
| KNN | 0.7536 | 0.5367 | 0.5348 | 0.5357 | 0.7815 |

측정 환경: pandas 3.0.5 · scikit-learn 1.9.0 · xgboost 3.4.1

2025년에 처음 보고한 값은 ROC-AUC 0.842였어요. 위 환경에서 다시 계산하니 **0.8414**가 나왔습니다.
라이브러리 버전에 따라 소수 셋째 자리가 달라질 수 있어서, 앞으로는 이 스크립트가 출력한 값을 씁니다.

계약 유형별 이탈률 (원자료 7,043행)

| 계약 유형 | 이탈률 | 고객 수 |
|---|---|---|
| Month-to-month | 42.71% | 3,875 |
| One year | 11.27% | 1,473 |
| Two year | 2.83% | 1,695 |
