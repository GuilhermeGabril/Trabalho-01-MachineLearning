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

dados = pd.read_csv(r'C:\Users\guilh\OneDrive\Área de Trabalho\Trabalho-Machine-Learning\Steel_industry_data.csv')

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


# COMEÇO DO EXPERIMENTO – 30 ITERAÇÕES

# Resultados com Dados PRÉ-PROCESSADOS
result_dt_normal_pre = []
result_rf_normal_pre = []
result_dt_pso_pre    = []
result_rf_pso_pre    = []

# Resultados com Dados ORIGINAIS
result_dt_pso_orig   = []
result_rf_pso_orig   = []

for iter in range(30):

    print(f"\n ITERAÇÃO {iter+1} / 30 ")

    # PREPARAÇÃO DOS DADOS PRÉ-PROCESSADOS

    # Padronização
    X_scaled = StandardScaler().fit_transform(X_original)

    # Balanceamento
    rus = RandomUnderSampler(random_state=iter)
    X_res, y_res = rus.fit_resample(X_scaled, y_original)

    # HOLDOUT – PRÉ-PROCESSADO
    X_train_pre, X_test_pre, y_train_pre, y_test_pre = train_test_split(
        X_res, y_res, test_size=0.20, random_state=iter, stratify=y_res
    )
    
    # HOLDOUT – ORIGINAL
    X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
        X_original, y_original, test_size=0.20, random_state=iter, stratify=y_original
    )



    # 1) MODELOS NORMAIS (Pré-processado, Sem PSO)

    modelo_dt = DecisionTreeClassifier(random_state=iter)
    modelo_rf = RandomForestClassifier(random_state=iter)

    result_dt_normal_pre.append(
        avaliar_modelo(modelo_dt, X_train_pre, y_train_pre, X_test_pre, y_test_pre)
    )
    result_rf_normal_pre.append(
        avaliar_modelo(modelo_rf, X_train_pre, y_train_pre, X_test_pre, y_test_pre)
    )


    # 2) PSO – OTIMIZAÇÃO DECISION TREE (Pré-processado)

    def pso_dt_pre(params):
        params = params.astype(int)
        scores = []
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=iter)
        for max_depth, min_split in params:
            model = DecisionTreeClassifier(max_depth=max_depth,
                                           min_samples_split=min_split,
                                           random_state=iter)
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

    modelo_dt_pso_pre = DecisionTreeClassifier(
        max_depth=best_dt_depth_pre,
        min_samples_split=best_dt_split_pre,
        random_state=iter
    )
    result_dt_pso_pre.append(
        avaliar_modelo(modelo_dt_pso_pre, X_train_pre, y_train_pre, X_test_pre, y_test_pre)
    )


    # 3) PSO – OTIMIZAÇÃO RANDOM FOREST (Pré-processado)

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

    modelo_rf_pso_pre = RandomForestClassifier(
        n_estimators=best_rf_estim_pre,
        max_depth=best_rf_depth_pre,
        random_state=iter
    )
    result_rf_pso_pre.append(
        avaliar_modelo(modelo_rf_pso_pre, X_train_pre, y_train_pre, X_test_pre, y_test_pre)
    )
    

    # 4) PSO – OTIMIZAÇÃO DECISION TREE (Original)

    def pso_dt_orig(params):
        params = params.astype(int)
        scores = []
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=iter)
        for max_depth, min_split in params:
            model = DecisionTreeClassifier(max_depth=max_depth,
                                           min_samples_split=min_split,
                                           random_state=iter)
            score = cross_val_score(model, X_train_orig, y_train_orig, cv=kfold,
                                    scoring='accuracy').mean()
            scores.append(-score)
        return np.array(scores)

    pso_dt_opt.optimize(pso_dt_orig, iters=20) # Reutilizando a instância, apenas mudando a função de custo
    _, best_pos_dt_orig = pso_dt_opt.optimize(pso_dt_orig, iters=20)
    best_dt_depth_orig = int(best_pos_dt_orig[0])
    best_dt_split_orig = int(best_pos_dt_orig[1])

    modelo_dt_pso_orig = DecisionTreeClassifier(
        max_depth=best_dt_depth_orig,
        min_samples_split=best_dt_split_orig,
        random_state=iter
    )
    result_dt_pso_orig.append(
        avaliar_modelo(modelo_dt_pso_orig, X_train_orig, y_train_orig, X_test_orig, y_test_orig)
    )


    # 5) PSO – OTIMIZAÇÃO RANDOM FOREST (Original)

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

    pso_rf_opt.optimize(pso_rf_orig, iters=20) # Reutilizando a instância, apenas mudando a função de custo
    _, best_pos_rf_orig = pso_rf_opt.optimize(pso_rf_orig, iters=20)
    best_rf_estim_orig = int(best_pos_rf_orig[0])
    best_rf_depth_orig = int(best_pos_rf_orig[1])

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

print("\n  Decision Tree NORMAL (Pré-processado)")
print(media_desvio(result_dt_normal_pre))

print("\n Decision Tree PSO (Pré-processado)")
print(media_desvio(result_dt_pso_pre))

print("\n Decision Tree PSO (Original)")
print(media_desvio(result_dt_pso_orig))

print("\n Random Forest NORMAL (Pré-processado)")
print(media_desvio(result_rf_normal_pre))

print("\n Random Forest PSO (Pré-processado)")
print(media_desvio(result_rf_pso_pre))

print("\n Random Forest PSO (Original)")
print(media_desvio(result_rf_pso_orig))


# TESTE DE WILCOXON

# Extração das Acurácias
# Pré-processado (Normal vs PSO)
acc_dt_norm_pre = [r["acc"] for r in result_dt_normal_pre]
acc_dt_pso_pre  = [r["acc"] for r in result_dt_pso_pre]

acc_rf_norm_pre = [r["acc"] for r in result_rf_normal_pre]
acc_rf_pso_pre  = [r["acc"] for r in result_rf_pso_pre]

# PSO (Original vs Pré-processado)
acc_dt_pso_orig = [r["acc"] for r in result_dt_pso_orig]
acc_rf_pso_orig = [r["acc"] for r in result_rf_pso_orig]


print("\n  TESTE WILCOXON  \n")

# CASO 1: PSO (Original vs. Pré-processado)
print(" Decision Tree PSO (Original vs. Pré-processado)")
print("p-valor:", wilcoxon(acc_dt_pso_orig, acc_dt_pso_pre).pvalue)

print("\n Random Forest PSO (Original vs. Pré-processado)")
print("p-valor:", wilcoxon(acc_rf_pso_orig, acc_rf_pso_pre).pvalue)

print("\n---")

# CASO 2: Pré-processado (Normal vs. PSO)
print(" Decision Tree (Normal vs. PSO) – Dados Pré-processados")
print("p-valor:", wilcoxon(acc_dt_norm_pre, acc_dt_pso_pre).pvalue)

print("\n Random Forest (Normal vs. PSO) – Dados Pré-processados")
print("p-valor:", wilcoxon(acc_rf_norm_pre, acc_rf_pso_pre).pvalue)



# MELHOR MODELO DE CADA CASO


print("\n  MELHORES MODELOS  \n")

# Melhores DT (PSO Original vs PSO Pré-processado)
if np.mean(acc_dt_pso_pre) > np.mean(acc_dt_pso_orig):
    print("Melhor Decision Tree PSO: Pré-processado")
else:
    print("Melhor Decision Tree PSO: Original")
    
# Melhores RF (PSO Original vs PSO Pré-processado)
if np.mean(acc_rf_pso_pre) > np.mean(acc_rf_pso_orig):
    print("Melhor Random Forest PSO: Pré-processado")
else:
    print("Melhor Random Forest PSO: Original")

print("\n---")

# Melhores DT (Normal vs PSO em Pré-processado)
if np.mean(acc_dt_pso_pre) > np.mean(acc_dt_norm_pre):
    print("Melhor Decision Tree em Pré-processado: PSO")
else:
    print("Melhor Decision Tree em Pré-processado: Normal")

# Melhores RF (Normal vs PSO em Pré-processado)
if np.mean(acc_rf_pso_pre) > np.mean(acc_rf_norm_pre):
    print("Melhor Random Forest em Pré-processado: PSO")
else:
    print("Melhor Random Forest em Pré-processado: Normal")