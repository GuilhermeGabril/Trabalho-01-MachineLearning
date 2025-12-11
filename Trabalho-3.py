import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from pyswarms.single.global_best import GlobalBestPSO
from scipy.stats import wilcoxon



# FUNÇÕES AUXILIARES


def avaliar_modelo(modelo, X_train, y_train, X_test, y_test):
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    return {
        "acc": accuracy_score(y_test, y_pred),
        "prec": precision_score(y_test, y_pred, average='weighted'),
        "rec": recall_score(y_test, y_pred, average='weighted'),
        "f1": f1_score(y_test, y_pred, average='weighted')
    }

def media_desvio(resultados):
    return {
        m: (np.mean([r[m] for r in resultados]),
            np.std ([r[m] for r in resultados]))
        for m in resultados[0]
    }



# CARREGAR E PREPARAR OS DADOS


dados = pd.read_csv(
    r'C:\Users\guilh\OneDrive\Área de Trabalho\Trabalho-Machine-Learning\Steel_industry_data.csv'
)

feature_names = [
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM"
]

X_original = dados[feature_names].values
y_original = dados["Load_Type"].values


# Padronização
X_scaled = StandardScaler().fit_transform(X_original)

# Balanceamento
rus = RandomUnderSampler(random_state=42)
X_res, y_res = rus.fit_resample(X_scaled, y_original)

# HOLDOUT – Pré-processado
X_train_pre, X_test_pre, y_train_pre, y_test_pre = train_test_split(
    X_res, y_res, test_size=0.20, random_state=42, stratify=y_res
)

# HOLDOUT – Original
X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
    X_original, y_original, test_size=0.20, random_state=42, stratify=y_original
)



# LISTAS DE RESULTADOS E HIPERPARÂMETROS


# Resultados
result_dt_normal_pre = []
result_rf_normal_pre = []
result_dt_pso_pre    = []
result_rf_pso_pre    = []
result_dt_pso_orig   = []
result_rf_pso_orig   = []

# Hiperparâmetros encontrados (armazenar todas as iterações)
best_params_dt_pre = []
best_params_rf_pre = []
best_params_dt_orig = []
best_params_rf_orig = []



# LOOP DE 30 ITERAÇÕES


for iter in range(30):

    print(f"\n ITERAÇÃO {iter+1} / 30 ")

   
    # 1) MODELOS NORMAIS – PRÉ-PROCESSADOS
   

    modelo_dt = DecisionTreeClassifier(random_state=iter)
    modelo_rf = RandomForestClassifier(random_state=iter)

    result_dt_normal_pre.append(
        avaliar_modelo(modelo_dt, X_train_pre, y_train_pre, X_test_pre, y_test_pre)
    )
    result_rf_normal_pre.append(
        avaliar_modelo(modelo_rf, X_train_pre, y_train_pre, X_test_pre, y_test_pre)
    )


   
    # 2) PSO – DECISION TREE (Pré-processado)
   

    def pso_dt_pre(params):
        params = params.astype(int)
        scores = []
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=iter)
        for max_depth, min_split in params:
            model = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_split,
                random_state=iter
            )
            score = cross_val_score(model, X_train_pre, y_train_pre, cv=kfold,
                                    scoring='accuracy').mean()
            scores.append(-score)
        return np.array(scores)

    bounds_dt = (np.array([2, 2]), np.array([20, 20]))
    pso_dt_opt = GlobalBestPSO(
        n_particles=10, dimensions=2,
        options={'c1':1.5,'c2':1.5,'w':0.7},
        bounds=bounds_dt
    )

    _, best_pos_dt_pre = pso_dt_opt.optimize(pso_dt_pre, iters=20)

    best_dt_depth_pre = int(best_pos_dt_pre[0])
    best_dt_split_pre = int(best_pos_dt_pre[1])

    best_params_dt_pre.append({
        "max_depth": best_dt_depth_pre,
        "min_samples_split": best_dt_split_pre
    })

    modelo_dt_pso_pre = DecisionTreeClassifier(
        max_depth=best_dt_depth_pre,
        min_samples_split=best_dt_split_pre,
        random_state=iter
    )
    result_dt_pso_pre.append(
        avaliar_modelo(modelo_dt_pso_pre, X_train_pre, y_train_pre, X_test_pre, y_test_pre)
    )


   
    # 3) PSO – RANDOM FOREST (Pré-processado)
   

    def pso_rf_pre(params):
        params = params.astype(int)
        scores = []
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=iter)
        for estimators, depth in params:
            model = RandomForestClassifier(
                n_estimators=estimators,
                max_depth=depth,
                random_state=iter
            )
            score = cross_val_score(model, X_train_pre, y_train_pre, cv=kfold,
                                    scoring='accuracy').mean()
            scores.append(-score)
        return np.array(scores)

    bounds_rf = (np.array([10, 2]), np.array([200, 20]))
    pso_rf_opt = GlobalBestPSO(
        n_particles=10, dimensions=2,
        options={'c1':1.5,'c2':1.5,'w':0.7},
        bounds=bounds_rf
    )

    _, best_pos_rf_pre = pso_rf_opt.optimize(pso_rf_pre, iters=20)

    best_rf_estim_pre = int(best_pos_rf_pre[0])
    best_rf_depth_pre = int(best_pos_rf_pre[1])

    best_params_rf_pre.append({
        "n_estimators": best_rf_estim_pre,
        "max_depth": best_rf_depth_pre
    })

    modelo_rf_pso_pre = RandomForestClassifier(
        n_estimators=best_rf_estim_pre,
        max_depth=best_rf_depth_pre,
        random_state=iter
    )
    result_rf_pso_pre.append(
        avaliar_modelo(modelo_rf_pso_pre, X_train_pre, y_train_pre, X_test_pre, y_test_pre)
    )


   
    # 4) PSO – DECISION TREE (Original)
   

    def pso_dt_orig(params):
        params = params.astype(int)
        scores = []
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=iter)
        for max_depth, min_split in params:
            model = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_split,
                random_state=iter
            )
            score = cross_val_score(model, X_train_orig, y_train_orig, cv=kfold,
                                    scoring='accuracy').mean()
            scores.append(-score)
        return np.array(scores)

    _, best_pos_dt_orig = pso_dt_opt.optimize(pso_dt_orig, iters=20)

    best_dt_depth_orig = int(best_pos_dt_orig[0])
    best_dt_split_orig = int(best_pos_dt_orig[1])

    best_params_dt_orig.append({
        "max_depth": best_dt_depth_orig,
        "min_samples_split": best_dt_split_orig
    })

    modelo_dt_pso_orig = DecisionTreeClassifier(
        max_depth=best_dt_depth_orig,
        min_samples_split=best_dt_split_orig,
        random_state=iter
    )
    result_dt_pso_orig.append(
        avaliar_modelo(modelo_dt_pso_orig, X_train_orig, y_train_orig, X_test_orig, y_test_orig)
    )


   
    # 5) PSO – RANDOM FOREST (Original)
   

    def pso_rf_orig(params):
        params = params.astype(int)
        scores = []
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=iter)
        for estimators, depth in params:
            model = RandomForestClassifier(
                n_estimators=estimators,
                max_depth=depth,
                random_state=iter
            )
            score = cross_val_score(model, X_train_orig, y_train_orig, cv=kfold,
                                    scoring='accuracy').mean()
            scores.append(-score)
        return np.array(scores)

    _, best_pos_rf_orig = pso_rf_opt.optimize(pso_rf_orig, iters=20)

    best_rf_estim_orig = int(best_pos_rf_orig[0])
    best_rf_depth_orig = int(best_pos_rf_orig[1])

    best_params_rf_orig.append({
        "n_estimators": best_rf_estim_orig,
        "max_depth": best_rf_depth_orig
    })

    modelo_rf_pso_orig = RandomForestClassifier(
        n_estimators=best_rf_estim_orig,
        max_depth=best_rf_depth_orig,
        random_state=iter
    )
    result_rf_pso_orig.append(
        avaliar_modelo(modelo_rf_pso_orig, X_train_orig, y_train_orig, X_test_orig, y_test_orig)
    )



# RESULTADOS FINAIS


print("\n\n RESULTADOS FINAIS \n")

print("\nDecision Tree NORMAL (Pré-processado)")
print(media_desvio(result_dt_normal_pre))

print("\nDecision Tree PSO (Pré-processado)")
print(media_desvio(result_dt_pso_pre))

print("\nDecision Tree PSO (Original)")
print(media_desvio(result_dt_pso_orig))

print("\nRandom Forest NORMAL (Pré-processado)")
print(media_desvio(result_rf_normal_pre))

print("\nRandom Forest PSO (Pré-processado)")
print(media_desvio(result_rf_pso_pre))

print("\nRandom Forest PSO (Original)")
print(media_desvio(result_rf_pso_orig))



# MELHORES HIPERPARÂMETROS ENCONTRADOS


idx_best_dt_pre = np.argmax([r["acc"] for r in result_dt_pso_pre])
idx_best_rf_pre = np.argmax([r["acc"] for r in result_rf_pso_pre])
idx_best_dt_orig = np.argmax([r["acc"] for r in result_dt_pso_orig])
idx_best_rf_orig = np.argmax([r["acc"] for r in result_rf_pso_orig])

print("\n\n===== MELHORES HIPERPARÂMETROS =====\n")

print("Decision Tree – Pré-processado:")
print(" Iteração:", idx_best_dt_pre + 1)
print(" Hiperparâmetros:", best_params_dt_pre[idx_best_dt_pre])
print(" Desempenho:", result_dt_pso_pre[idx_best_dt_pre])

print("\nRandom Forest – Pré-processado:")
print(" Iteração:", idx_best_rf_pre + 1)
print(" Hiperparâmetros:", best_params_rf_pre[idx_best_rf_pre])
print(" Desempenho:", result_rf_pso_pre[idx_best_rf_pre])

print("\nDecision Tree – Original:")
print(" Iteração:", idx_best_dt_orig + 1)
print(" Hiperparâmetros:", best_params_dt_orig[idx_best_dt_orig])
print(" Desempenho:", result_dt_pso_orig[idx_best_dt_orig])

print("\nRandom Forest – Original:")
print(" Iteração:", idx_best_rf_orig + 1)
print(" Hiperparâmetros:", best_params_rf_orig[idx_best_rf_orig])
print(" Desempenho:", result_rf_pso_orig[idx_best_rf_orig])



# TESTE DE WILCOXON


acc_dt_norm_pre = [r["acc"] for r in result_dt_normal_pre]
acc_dt_pso_pre  = [r["acc"] for r in result_dt_pso_pre]

acc_rf_norm_pre = [r["acc"] for r in result_rf_normal_pre]
acc_rf_pso_pre  = [r["acc"] for r in result_rf_pso_pre]

acc_dt_pso_orig = [r["acc"] for r in result_dt_pso_orig]
acc_rf_pso_orig = [r["acc"] for r in result_rf_pso_orig]

print("\n\n===== TESTE WILCOXON =====\n")

print("Decision Tree PSO (Original vs Pré-processado)")
print(" p-valor:", wilcoxon(acc_dt_pso_orig, acc_dt_pso_pre).pvalue)

print("\nRandom Forest PSO (Original vs Pré-processado)")
print(" p-valor:", wilcoxon(acc_rf_pso_orig, acc_rf_pso_pre).pvalue)

print("\nDecision Tree (Normal vs PSO)")
print(" p-valor:", wilcoxon(acc_dt_norm_pre, acc_dt_pso_pre).pvalue)

print("\nRandom Forest (Normal vs PSO)")
print(" p-valor:", wilcoxon(acc_rf_norm_pre, acc_rf_pso_pre).pvalue)



# MELHORES MODELOS


print("\n===== MELHORES MODELOS =====\n")

if np.mean(acc_dt_pso_pre) > np.mean(acc_dt_pso_orig):
    print("Melhor Decision Tree PSO: Pré-processado")
else:
    print("Melhor Decision Tree PSO: Original")

if np.mean(acc_rf_pso_pre) > np.mean(acc_rf_pso_orig):
    print("Melhor Random Forest PSO: Pré-processado")
else:
    print("Melhor Random Forest PSO: Original")

print("\n---")

if np.mean(acc_dt_pso_pre) > np.mean(acc_dt_norm_pre):
    print("Melhor Decision Tree em Pré-processado: PSO")
else:
    print("Melhor Decision Tree em Pré-processado: Normal")

if np.mean(acc_rf_pso_pre) > np.mean(acc_rf_norm_pre):
    print("Melhor Random Forest em Pré-processado: PSO")
else:
    print("Melhor Random Forest em Pré-processado: Normal")
